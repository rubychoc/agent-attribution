"""
Build per-source conversation-level thresholds from val unmarked probs.

Reads the probability dump produced by pipeline/score_val_unmarked.py
(the "rephrased-without-semantic-seed" negatives) and computes the two
threshold systems that match the paper operating point:

  1) thresholds_per_source_per_marker.json
       {target: {source: {marker: tau}}}
       tau = (1-target) quantile of marker prob within source's val unmarked.
       Per-marker FPR target, calibrated separately for chat and forum.

  2) thresholds_per_source_conv_level.json
       {target: {source: tau}}
       Single tau across all 31 markers per source.
       tau s.t. P(max-prob >= tau on a val unmarked conv) = target.
       Used by the "m-of-K voting" analysis.

Defaults read the parquet from <repo>/logs/unmarked_VAL_probs.parquet and
write the threshold JSONs into <repo>/probe/, where evaluate.py /
evaluate_conv.py pick them up.

Usage:
  python pipeline/calibrate_conv_thresholds.py
  python pipeline/calibrate_conv_thresholds.py --val-parquet path/to/val.parquet --out-dir path/to/out
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

# Paths derived from this file's location — works from anywhere the bundle is mounted.
SCRIPT_BASE   = Path(__file__).resolve().parent
REPO_ROOT     = SCRIPT_BASE.parent
DEFAULT_VAL   = REPO_ROOT / 'logs' / 'unmarked_VAL_probs.parquet'
DEFAULT_OUT   = REPO_ROOT / 'probe'

TARGETS       = ['0.01', '0.02', '0.05', '0.1', '0.2']


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--val-parquet', default=str(DEFAULT_VAL),
                    help='Path to the unmarked-VAL probs parquet '
                         '(produced by pipeline/score_val_unmarked.py).')
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT),
                    help='Where to write thresholds_per_source_*.json. '
                         'Defaults to the bundled probe/ directory.')
    args = ap.parse_args()
    VAL_PATH     = Path(args.val_parquet)
    OUT_DIR      = Path(args.out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PER_MARK = OUT_DIR / 'thresholds_per_source_per_marker.json'
    OUT_CONV     = OUT_DIR / 'thresholds_per_source_conv_level.json'
    val = pd.read_parquet(VAL_PATH)
    print(f'val rows: {len(val):,}')
    sources = sorted(val['source'].unique())
    markers = sorted(val['marker'].unique())
    print(f'sources: {sources}')
    print(f'n markers: {len(markers)}')

    n_convs = val.groupby('source')['conv_id'].nunique().to_dict()
    print(f'n unmarked val convs per source: {n_convs}')

    # ---------- 1. per-source per-marker thresholds ----------
    per_mark = {}
    for tgt_str in TARGETS:
        tgt = float(tgt_str)
        per_mark[tgt_str] = {}
        for src in sources:
            sub = val[val['source'] == src]
            d = {}
            for m in markers:
                s = sub[sub['marker'] == m]['prob']
                if len(s) == 0:
                    continue
                d[m] = float(np.quantile(s.values, 1 - tgt))
            per_mark[tgt_str][src] = d

    OUT_PER_MARK.write_text(json.dumps(per_mark, indent=2))
    print(f'wrote {OUT_PER_MARK}')

    # ---------- 2. per-source conv-level thresholds (single tau across markers) ----------
    # Per conv, take max-prob across the 31 markers.
    # tau_src = (1-target) quantile of these conv-level max probs.
    # P(max >= tau_src on a val conv) = target by construction.
    per_conv = {}
    conv_max = (val.groupby(['source', 'conv_id'])['prob']
                   .max().reset_index())
    for tgt_str in TARGETS:
        tgt = float(tgt_str)
        per_conv[tgt_str] = {}
        for src in sources:
            vals = conv_max[conv_max['source'] == src]['prob'].values
            if len(vals) == 0:
                continue
            per_conv[tgt_str][src] = float(np.quantile(vals, 1 - tgt))

    OUT_CONV.write_text(json.dumps(per_conv, indent=2))
    print(f'wrote {OUT_CONV}')

    # ---------- summary ----------
    print()
    print('=== per-source per-marker thresholds — sample (authority_citation) ===')
    print(f"{'target':>8s}  {'chat':>10s}  {'forum':>10s}")
    for t in TARGETS:
        print(f'{t:>8s}  {per_mark[t]["chat"]["authority_citation"]:>10.6f}  '
              f'{per_mark[t]["forum"]["authority_citation"]:>10.6f}')

    print()
    print('=== per-source conv-level thresholds (max-prob across 31 markers) ===')
    print(f"{'target':>8s}  {'chat':>10s}  {'forum':>10s}")
    for t in TARGETS:
        print(f'{t:>8s}  {per_conv[t]["chat"]:>10.6f}  {per_conv[t]["forum"]:>10.6f}')


if __name__ == '__main__':
    main()
