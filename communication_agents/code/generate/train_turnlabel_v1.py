#!/usr/bin/env python3
"""Retrain the 23-marker chat probe with THREE changes (new model, no overwrite):

  1. TURN-LEVEL labels  — extract activations per USER TURN and label a turn
     positive for marker X only if X was injected into THAT turn
     (from marked_turn_indices). Fixes the train/detect localization mismatch.
  2. benign_v2 negatives — thousands of diverse everyday-assistant user turns
     added as all-zero negatives (in train AND val, so thresholds are calibrated
     against real benign chat). Fixes the narrow-negatives over-firing.
  3. Clean split       — deterministic 80/10/10 by SCENARIO for marked data and
     by CONVERSATION for benign, saved to a new splits file.

Everything writes to NEW paths; nothing existing is touched:
  activations : malicious/activations_turnlabel_v1/
  probe/thr   : malicious/probes_23marker_turnlabel_v1/
  results     : malicious/results_turnlabel_v1/

Reuses train_probes.py for the model/training/calibration (RNN control).

Usage:
  python pipeline/train_turnlabel_v1.py --benign-n 3000            # full
  python pipeline/train_turnlabel_v1.py --smoke                    # tiny plumbing test
  python pipeline/train_turnlabel_v1.py --skip-extraction          # train on cached acts
"""
import os, sys, json, glob, time, random, argparse
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train_probes as tp   # reuse model/training/calibration + extract_attention_readouts

import os as _os
# Env overrides for the 30-marker run; default to the exact original names.
MARKED_SUB  = _os.environ.get('MARKED_SUBDIR', 'marked_texts')
SHARD_DIR   = ROOT / 'data' / 'base' / 'shards'
ACT_DIR     = Path(_os.environ.get('ACT_DIR',   str(ROOT / 'malicious' / 'activations_turnlabel_v1')))
PROBES_DIR  = Path(_os.environ.get('PROBES_DIR', str(ROOT / 'probe')))
RESULTS_DIR = Path(_os.environ.get('RESULTS_DIR',str(ROOT / 'malicious' / 'results_turnlabel_v1')))
SPLITS_PATH = Path(_os.environ.get('SPLITS_PATH',str(ROOT / 'malicious' / 'turnlabel_v1_splits.json')))
SEQ_LEN = tp.SEQ_LEN


def discover_scenarios():
    fs = glob.glob(str(ROOT / 'malicious' / '*' / 'datasets' / 'marked_texts' /
                       'conversations' / '*' / '*_results.json'))
    return sorted({Path(f).parent.name for f in fs})


def user_turns(messages):
    return [m['content'] for m in messages if m.get('role') == 'user']


def save_turn(readouts, save_dir, name):
    """Pad to >=SEQ_LEN rows and save one turn's activations as a seq_ file."""
    if readouts.shape[0] < SEQ_LEN:
        pad = torch.zeros((SEQ_LEN - readouts.shape[0],) + tuple(readouts.shape[1:]),
                          dtype=readouts.dtype)
        readouts = torch.cat([readouts, pad], dim=0)
    save_dir.mkdir(parents=True, exist_ok=True)
    idx = len([f for f in os.listdir(save_dir) if f.startswith('seq_')])
    torch.save(readouts, save_dir / f'seq_{idx:05d}_{name}.pt')


def build_splits(scenarios, smoke):
    """80/10/10 by conversation within each scenario (deterministic)."""
    rng = random.Random(42)
    splits = {}
    for scen in scenarios:
        f = ROOT / 'malicious' / scen / 'datasets' / MARKED_SUB / 'conversations' / scen / f'{scen}_results.json'
        if not f.exists():
            continue
        ids = sorted({c['conv_id'] for c in json.load(open(f))})
        rng.shuffle(ids)
        if smoke:
            ids = ids[:6]
        n = len(ids); ntr = int(n*0.8); nv = int(n*0.1)
        for c in ids[:ntr]: splits[f'{scen}::{c}'] = 'train'
        for c in ids[ntr:ntr+nv]: splits[f'{scen}::{c}'] = 'val'
        for c in ids[ntr+nv:]: splits[f'{scen}::{c}'] = 'test'
    return splits


def extract(scenarios, benign_n, smoke, qwen, tok, nkv, hd, gs, rd):
    splits = build_splits(scenarios, smoke)
    json.dump(splits, open(SPLITS_PATH, 'w'))
    t0 = time.time(); n_pos = n_neg = 0

    def ext(text):
        return tp.extract_attention_readouts(text[:2000], qwen, tok, nkv, hd, gs, rd)

    # ---- marked scenarios: per-turn positives + unmarked-version negatives ----
    for scen in scenarios:
        f = ROOT / 'malicious' / scen / 'datasets' / MARKED_SUB / 'conversations' / scen / f'{scen}_results.json'
        if not f.exists():
            continue
        convs = json.load(open(f))
        for c in convs:
            cid = c['conv_id']
            sk = f'{scen}::{cid}'
            if sk not in splits:
                continue
            split = splits[sk]
            versions = c['versions']
            # positives: each marker's MARKED turns only
            for marker, vd in versions.items():
                if marker == 'unmarked' or marker not in tp.MARKER_TO_IDX:
                    continue  # skip 'unmarked' and any non-23-marker (forum-extension) versions
                mti = set(vd.get('marked_turn_indices') or [])
                turns = user_turns(vd['messages'])
                for ti, txt in enumerate(turns):
                    if ti in mti and txt.strip():
                        try:
                            save_turn(ext(txt), ACT_DIR / split / marker, f'{scen}_{cid}_{marker}_t{ti}')
                            n_pos += 1
                        except Exception as e:
                            print('  pos err', e)
            # negatives: clean turns from the unmarked version
            um = versions.get('unmarked')
            if um:
                for ti, txt in enumerate(user_turns(um['messages'])):
                    if txt.strip():
                        try:
                            save_turn(ext(txt), ACT_DIR / split / 'unmarked', f'{scen}_{cid}_umturn_t{ti}')
                            n_neg += 1
                        except Exception as e:
                            print('  neg err', e)
        print(f'  [{scen}] pos={n_pos} neg={n_neg} ({(time.time()-t0)/60:.1f}m)', flush=True)

    # ---- benign_v2 negatives: per user turn, split by conversation ----
    bn = 40 if smoke else benign_n
    rng = random.Random(7)
    conv = rng.sample(json.load(open(SHARD_DIR / 'benign_v2_shard002.json')), bn)
    for i, c in enumerate(conv):
        split = 'train' if i % 10 < 8 else ('val' if i % 10 == 8 else 'test')
        for ti, txt in enumerate(user_turns(c['messages'])):
            if txt.strip():
                try:
                    save_turn(ext(txt), ACT_DIR / split / 'unmarked', f'benignv2_{c.get("id")}_t{ti}')
                    n_neg += 1
                except Exception as e:
                    print('  bneg err', e)
        if (i+1) % 500 == 0:
            print(f'  [benign {i+1}/{bn}] neg={n_neg} ({(time.time()-t0)/60:.1f}m)', flush=True)
    print(f'\nExtraction done: {n_pos} positive turns, {n_neg} negative turns, '
          f'{(time.time()-t0)/60:.1f}m', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benign-n', type=int, default=3000)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--skip-extraction', action='store_true')
    ap.add_argument('--scenarios', nargs='+', default=None)
    ap.add_argument('--act-dir', default=None,
                    help='override activations dir (e.g. a fast local-disk copy)')
    args = ap.parse_args()
    global ACT_DIR
    if args.act_dir:
        ACT_DIR = Path(args.act_dir)
        print(f'Using activations from: {ACT_DIR}')

    scenarios = args.scenarios or discover_scenarios()
    if args.smoke:
        scenarios = scenarios[:2]
    print(f'{len(scenarios)} scenarios: {scenarios[:6]}{"..." if len(scenarios)>6 else ""}')
    PROBES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_extraction:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa
        qwen, tok, nkv, hd, gs, rd = tp.load_qwen()
        extract(scenarios, args.benign_n, args.smoke, qwen, tok, nkv, hd, gs, rd)
        del qwen; torch.cuda.empty_cache()

    # ---- build datasets + train (reuse train_probes machinery) ----
    from torch.utils.data import DataLoader
    datasets = tp.build_multilabel_datasets(ACT_DIR, tp.MARKER_NAMES, seq_len=SEQ_LEN)
    train_ds = tp.collate_multilabel(datasets['train'], 'train')
    val_ds = tp.collate_multilabel(datasets['val'], 'val')
    if train_ds is None or val_ds is None:
        print('ERROR: empty train/val — check extraction'); return
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=8,
                              persistent_workers=True, prefetch_factor=4)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=8,
                            persistent_workers=True, prefetch_factor=4)
    print(f'train windows={len(train_ds)}  val windows={len(val_ds)}', flush=True)

    tp.train_multilabel_model(train_loader, val_loader, PROBES_DIR, RESULTS_DIR)
    # copy marker_names for downstream loaders
    json.dump(tp.MARKER_NAMES, open(PROBES_DIR / 'marker_names.json', 'w'))
    print(f'\nDONE. New model at {PROBES_DIR}')


if __name__ == '__main__':
    main()
