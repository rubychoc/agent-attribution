#!/usr/bin/env python3
"""Score one generated shard with the 30-marker probe.

Identical scoring protocol to verify_final/verify_score.py -- same probe, same
USER-turns-only text, same max-over-windows then max-over-turns aggregation -- and
the same .npz schema, so keyquery_eval.py and figures.py read this corpus without
modification.

Extra fields versus the old corpus:
  key_index        which key (row of keys/keys_k{K}.json) the document carries
  n_applied        markers whose rewrite actually changed the text (validation L1)
  n_requested      markers we asked to insert

`planted` remains the requested key, so TPR is measured against the intended
watermark. n_applied lets the insertion success rate be reported alongside it,
which is what separates "the probe missed it" from "it was never inserted".

  python score_seeded.py --shard-id 0 --k 3 5 9
"""
import sys, json, glob, socket, hashlib, argparse, datetime
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import eval_benign_v2_fpr as E
from eval_lmsys_fpr import load_qwen, text_to_windows, DEVICE

PROBES = ROOT / 'probe'
BATCH = 256


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def score(convs, probe, n_markers, qwen):
    q, tok, nkv, hd, gs, rd = qwen
    docmax, turns_all, offs = [], [], [0]
    for c in convs:
        best = np.zeros(n_markers, dtype=np.float32)
        for m in c.get('messages', []):
            if m.get('role') != 'user':
                continue
            t = m.get('content') or ''
            if len(str(t).strip()) < 1:
                continue
            ws = text_to_windows(t, q, tok, nkv, hd, gs, rd)
            if not ws:
                continue
            X = torch.stack(list(ws))
            pr = []
            for i in range(0, len(X), BATCH):
                with torch.no_grad():
                    pr.append(torch.sigmoid(probe(X[i:i + BATCH].to(DEVICE))).float().cpu().numpy())
            tp = np.concatenate(pr).max(0)
            turns_all.append(tp.astype(np.float32))
            best = np.maximum(best, tp)
        docmax.append(best)
        offs.append(len(turns_all))
    tarr = np.stack(turns_all) if turns_all else np.zeros((0, n_markers), np.float32)
    return np.stack(docmax).astype(np.float32), tarr, np.array(offs, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-id', type=int, required=True)
    ap.add_argument('--k', type=int, nargs='+', default=[3, 5, 9])
    ap.add_argument('--texts', default=str(ROOT / 'data' / 'texts'))
    ap.add_argument('--out', default=str(ROOT / 'data' / 'scores'))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    todo = []
    for k in a.k:
        src = Path(a.texts) / f'rephrased_k{k}_shard{a.shard_id:02d}.json'
        dst = out / f'rephrased_k{k}_shard{a.shard_id:02d}.npz'
        if dst.exists():
            print(f'k={k}: already scored, skipping')
        elif not src.exists():
            print(f'k={k}: {src.name} not generated yet, skipping')
        else:
            todo.append((k, src, dst))
    if not todo:
        print('nothing to do'); return

    probe, _thr, markers = E.load_probe_dir(PROBES)
    assert len(markers) == 30
    midx = {m: i for i, m in enumerate(markers)}
    qwen = load_qwen()

    for k, src, dst in todo:
        docs = json.load(open(src))
        D, T, O = score(docs, probe, len(markers), qwen)

        P = np.zeros((len(docs), len(markers)), dtype=bool)
        for i, d in enumerate(docs):
            for name in d['markers_used']:
                P[i, midx[name]] = True
        bad = int((P.sum(1) != k).sum())
        assert bad == 0, f'{src.name}: {bad} docs do not carry exactly {k} planted markers'

        meta = json.dumps(dict(
            script='score_rephrased.py',
            scored_at=datetime.datetime.now().isoformat(timespec='seconds'),
            host=socket.gethostname(), source_json=str(src),
            source_sha256=sha256(src),
            probe_weights_sha256=sha256(PROBES / 'best_rnn_model.pth'),
            thresholds_sha256=sha256(PROBES / 'thresholds_fpr_sweep.json'),
            torch=torch.__version__, device=str(DEVICE)), indent=1)

        tmp = dst.with_suffix('.tmp.npz')
        np.savez_compressed(
            tmp, docmax=D, turnprobs=T, turn_offsets=O,
            doc_ids=np.array([d['doc_id'] for d in docs]),
            base_ids=np.array([d['base_id'] for d in docs]),
            planted=P, key_index=np.array([d['key_index'] for d in docs], dtype=np.int32),
            n_applied=np.array([d['n_markers_applied'] for d in docs], dtype=np.int16),
            n_requested=np.array([d['n_markers_requested'] for d in docs], dtype=np.int16),
            k=k, markers=np.array(markers), meta=meta)
        tmp.replace(dst)
        ap_, rq = sum(d['n_markers_applied'] for d in docs), sum(d['n_markers_requested'] for d in docs)
        print(f'k={k}: {len(D):,} docs, {len(T):,} turns, insertion {ap_/rq*100:.2f}% -> {dst.name}',
              flush=True)


if __name__ == '__main__':
    main()
