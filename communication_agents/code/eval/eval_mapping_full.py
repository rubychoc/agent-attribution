#!/usr/bin/env python3
"""Full-scale mapping eval: aggregate all shards -> EVAL_MAPPING.csv.

Same metrics as eval_mapping.py (evasion on K, displacement on sigma(K), benign
K-TPR reference) but concatenated over every scored shard, so the denominators
match the 180k rephrase/benign tables. Clean-side FPR is unchanged by this attack
(clean docs are not attacked) and is not recomputed here.

  python eval_mapping_full.py --k 3 5 9
"""
import argparse, json, glob, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCORES = REPO / 'data' / 'scores'
CLEAN = REPO / 'data' / 'clean'


def load_map():
    m = json.load(open(REPO / 'codebook' / 'marker_map.json'))
    return m['markers'], m['sigma']


def concat(glob_pat, field):
    files = sorted(glob.glob(glob_pat))
    return np.concatenate([np.load(f, allow_pickle=True)[field] for f in files]), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, nargs='+', default=[3, 5, 9])
    ap.add_argument('--threshold', type=float, default=0.005)
    ap.add_argument('--out', default=str(REPO / 'results' / 'EVAL_MAPPING.csv'))
    ap.add_argument('--clean', default='clean_shard019.npz',
                    help="filename or glob under plot_handoff/raw/clean used to calibrate "
                         "thresholds; 'clean_shard*.npz' uses all 190k innocent documents")
    a = ap.parse_args()

    markers, sigma = load_map()
    midx = {m: i for i, m in enumerate(markers)}
    sig_idx = np.array([midx[sigma[m]] for m in markers])
    cfiles = sorted(glob.glob(str(CLEAN / a.clean)))
    if not cfiles:
        raise SystemExit(f'no calibration files match {a.clean}')
    cal = np.concatenate([np.load(f, allow_pickle=True)['docmax'] for f in cfiles])
    print(f'calibrated on {len(cal):,} innocent documents from {len(cfiles)} shard(s)')
    thr = np.nextafter(np.quantile(cal, 1 - a.threshold, axis=0), np.inf)

    rows = []
    for k in a.k:
        Dm, nfm = concat(str(SCORES / f'mapped_k{k}_shard*.npz'), 'docmax')
        Pk, _ = concat(str(SCORES / f'mapped_k{k}_shard*.npz'), 'planted')
        Ds, nfs = concat(str(SCORES / f'seeded_k{k}_shard*.npz'), 'docmax')
        Ds = Ds[:len(Dm)]
        n = len(Dm)
        print(f'k={k}: {n:,} mapped docs from {nfm} shards (seeded ref {nfs} shards)')

        fired_m = Dm >= thr
        fired_s = Ds >= thr
        Psig = Pk[:, sig_idx]
        for m in range(1, k + 1):
            rows.append(dict(
                threshold=a.threshold, k=k, m=m, n=n,
                benign_tpr_K=round(float(((fired_s & Pk).sum(1) >= m).mean()), 5),
                evasion_tpr_K=round(float(((fired_m & Pk).sum(1) >= m).mean()), 5),
                displacement_tpr_sigmaK=round(float(((fired_m & Psig).sum(1) >= m).mean()), 5),
            ))

    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('wrote', outp)
    print(f"\n{'k':>2} {'m':>2} {'n':>7}  {'benign_K':>9} {'evasion_K':>10} {'displace_sK':>12}")
    for r in rows:
        print(f"{r['k']:>2} {r['m']:>2} {r['n']:>7}  {r['benign_tpr_K']:>9.3f} "
              f"{r['evasion_tpr_K']:>10.3f} {r['displacement_tpr_sigmaK']:>12.3f}")


if __name__ == '__main__':
    main()
