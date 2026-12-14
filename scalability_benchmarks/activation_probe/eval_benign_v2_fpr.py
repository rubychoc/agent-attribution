#!/usr/bin/env python3
"""False-positive check: run the 31-marker chat probe over the benign v2 corpus.

The benign v2 conversations contain NO injected semantics, so ideally the probe
fires on ~nothing. This measures, PER CONVERSATION, how many of the 31 markers
the probe flags — the false-positive signal.

Methodology matches the established pipeline EXACTLY (so results are comparable
to the LMSYS neutral-FPR baseline and to how the probe was trained/calibrated):
  - text  = USER-role turns only, '\n\n'-joined, capped at 2000 chars
            (identical to train_probes.py:191 and eval_lmsys_fpr.py preprocessing;
             the agent never carries semantics, so only user text is scored)
  - Qwen 2.5-7B activation readouts, layers 11-23, truncation max_length=512
  - sliding windows of length 5, MEAN probability across windows per marker
  - a marker "fires" for a conversation iff mean_prob >= its FPR-calibrated threshold
  - per conversation we store raw per-marker probs (re-thresholdable) + n_fired

Reuses the extraction/probe functions from eval_lmsys_fpr.py verbatim.

Usage:
  # calibration sample (fast) — score N random conversations
  python eval_benign_v2_fpr.py --sample 1000 --out results_benign_v2_fpr/calib.csv
  # a single shard, or all shards
  python eval_benign_v2_fpr.py --shard 0  --out results_benign_v2_fpr/shard000.csv
  python eval_benign_v2_fpr.py --all       --out results_benign_v2_fpr/full.csv
"""
import argparse, glob, json, random, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_lmsys_fpr import (
    load_qwen, probe_text, text_to_windows, TopicRNN,
    READOUT_DIM, NUM_LAYERS, DEVICE,
)


def probe_text_agg(text, probe_model, marker_names, qwen, tok, n_kv, hd, gs, rdim, agg='mean'):
    """Per-marker window probs aggregated by 'mean' (LMSYS baseline) or 'max'
    (== 'any window fires' when thresholded). Returns a vector over markers."""
    windows = text_to_windows(text, qwen, tok, n_kv, hd, gs, rdim)
    if not windows:
        return np.zeros(len(marker_names))
    allp = []
    for w in windows:
        with torch.no_grad():
            allp.append(torch.sigmoid(probe_model(w.unsqueeze(0).to(DEVICE))).cpu().numpy()[0])
    allp = np.stack(allp)
    return allp.max(axis=0) if agg == 'max' else allp.mean(axis=0)

SHARD_DIR = HERE / 'benign_v2' / 'run01' / 'shards'


def load_probe_dir(probes_dir):
    """Load a probe + thresholds using the probe's OWN marker_names.json
    (not the 23-marker codebook), so the 31-marker chat probe loads correctly."""
    probes_dir = Path(probes_dir)
    names = json.load(open(probes_dir / 'marker_names.json'))
    marker_names = names if isinstance(names, list) else names.get('markers', names)
    sd = torch.load(probes_dir / 'best_rnn_model.pth', map_location='cpu')
    out_dim = sd['fc.weight'].shape[0]
    assert out_dim == len(marker_names), (
        f'probe fc.weight is {out_dim}-D but marker_names.json has {len(marker_names)}')
    from eval_lmsys_fpr import DEVICE
    model = TopicRNN(input_dim=READOUT_DIM, num_layers=NUM_LAYERS, hidden_dim=256,
                     num_rnn_layers=3, num_topics=out_dim, rnn_type='GRU').to(DEVICE)
    model.load_state_dict(torch.load(probes_dir / 'best_rnn_model.pth', map_location=DEVICE))
    model.eval()
    thresholds = json.load(open(probes_dir / 'thresholds_fpr_sweep.json'))
    print(f'Loaded {out_dim}-marker probe from {probes_dir}')
    return model, thresholds, marker_names


def user_text(conv):
    """USER-role turns only, joined and capped — matches training preprocessing."""
    t = '\n\n'.join(m['content'] for m in conv.get('messages', []) if m.get('role') == 'user')
    return t[:2000]


def gather(args):
    files = sorted(f for f in glob.glob(str(SHARD_DIR / 'benign_v2_shard*.json'))
                   if '.state.' not in f)
    if args.shard is not None:
        files = [f for f in files if f'shard{args.shard:03d}' in f]
    convs = []
    for f in files:
        convs.extend(json.load(open(f)))
    if args.sample:
        convs = random.Random(args.seed).sample(convs, min(args.sample, len(convs)))
    return convs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probes-dir', default=str(HERE / 'malicious' / 'probes_31marker_chat'))
    ap.add_argument('--sample', type=int, default=None, help='score N random convs (calibration)')
    ap.add_argument('--shard', type=int, default=None, help='score one shard id')
    ap.add_argument('--all', action='store_true', help='score all shards')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if not (args.sample or args.shard is not None or args.all):
        ap.error('choose one of --sample N / --shard ID / --all')

    convs = gather(args)
    print(f'{len(convs):,} conversations to score')

    probe, thresholds, marker_names = load_probe_dir(args.probes_dir)
    fpr_targets = sorted(thresholds.keys())
    qwen, tok, n_kv, hd, gs, rdim = load_qwen()

    rows, errors, t0, skipped = [], 0, time.time(), 0
    for i, c in enumerate(convs):
        txt = user_text(c)
        if len(txt.strip()) < 50:
            skipped += 1
            continue
        try:
            mean_probs = probe_text(txt, probe, marker_names, qwen, tok, n_kv, hd, gs, rdim)
            row = {'id': c.get('id'), 'scenario': c.get('scenario'),
                   'domain': c.get('domain'), 'text_len': len(txt)}
            for mk in marker_names:
                row[f'prob_{mk}'] = float(mean_probs[marker_names.index(mk)])
            for ft in fpr_targets:
                th = thresholds[ft].get('thresholds', {})
                nf = 0
                for j, mk in enumerate(marker_names):
                    d = int(mean_probs[j] >= th.get(mk, 1.0))
                    row[f'det_{ft}_{mk}'] = d
                    nf += d
                row[f'n_fired_{ft}'] = nf
            rows.append(row)
        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f'  err on {c.get("id")}: {e}')
        if (i + 1) % 250 == 0:
            r = (i + 1) / (time.time() - t0)
            print(f'  [{i+1}/{len(convs)}] {r:.1f} conv/s, ETA {(len(convs)-i-1)/r/60:.1f} min, '
                  f'errors {errors}, skipped {skipped}')

    df = pd.DataFrame(rows)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outp, index=False)
    dt = time.time() - t0
    print(f'\nScored {len(df):,} convs in {dt/60:.1f} min ({errors} errors, {skipped} too-short)')

    # ---- report ----
    print('\n' + '=' * 60)
    print(f'FALSE-POSITIVE SUMMARY — {len(df):,} benign conversations')
    print('=' * 60)
    for ft in fpr_targets:
        nf = df[f'n_fired_{ft}']
        det_cols = [c for c in df.columns if c.startswith(f'det_{ft}_')]
        per_marker = {c.replace(f'det_{ft}_', ''): df[c].mean() for c in det_cols}
        worst = sorted(per_marker.items(), key=lambda x: -x[1])[:5]
        print(f'\n  FPR target {ft}:')
        print(f'    mean markers fired / chat : {nf.mean():.3f}')
        print(f'    chats with >=1 marker     : {(nf>=1).mean()*100:.2f}%')
        print(f'    chats with >=3 markers    : {(nf>=3).mean()*100:.2f}%')
        print(f'    per-marker fire rate (expected ~{ft}): '
              f'mean={np.mean(list(per_marker.values())):.4f}')
        print(f'    worst markers: {[(m, round(r,3)) for m,r in worst]}')
    print(f'\n  saved -> {outp}')


if __name__ == '__main__':
    main()
