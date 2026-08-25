#!/usr/bin/env python3
"""Evaluation at 180,000 seeded documents per k. Same definitions as FINAL_RESULTS.md.

The probabilities are already computed -- scores/*.npz holds the probe's output for
every document. This script only thresholds them and counts.

DEFINITIONS (unchanged from the 106-document evaluation)

  DEFENDER  knows its key -> flag iff >= m of ITS k key markers detected
  ATTACKER  does not      -> flag iff >= m of ANY of the 30 detected

  CLEAN FPR       180,000 clean documents, nothing inserted. Negatives only.
                  Defender averaged over every key in the table.
  SEEDED TPR      180,000 seeded documents per k, each queried with its own key.
  MISATTRIBUTION  the same documents queried with every key they do NOT carry
                  -- claiming someone else's document as your own.
  PRECISION       of everything a single-key query retrieves from the combined
                  corpus, the share that genuinely carries that key. Depends on
                  corpus composition, so the assumed mix is reported with it.

COUNTING
  For each (document, key) pair the overlap |fired & key| is computed once by
  matrix product, then histogrammed. Every m is read off as a suffix sum of that
  histogram, so the cost does not grow with the number of m values. Own-key pairs
  are histogrammed separately and subtracted, which separates TPR from
  misattribution exactly -- no sampling anywhere.

  python eval_180k.py  ->  RESULTS/EVAL_REPHRASE.csv / .txt
"""
import glob, json, csv, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCORES = REPO / 'data' / 'scores'
CLEAN = REPO / 'data' / 'clean'
KEYS = REPO / 'keys'
VF = CLEAN
KS = [3, 5, 9]
CHUNK = 20000


def suffix(h):
    """h[i] = count with overlap exactly i  ->  out[m] = count with overlap >= m."""
    return np.cumsum(h[::-1])[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='0.005,0.01,0.02')
    ap.add_argument('--calib-shard', type=int, default=19)
    ap.add_argument('--out', default=str(REPO / 'results' / 'EVAL_REPHRASE.txt'))
    a = ap.parse_args()

    cal = np.load(VF / f'clean_shard{a.calib_shard:03d}.npz')['docmax']
    Dc = np.concatenate([np.load(f)['docmax'] for f in sorted(glob.glob(str(VF / 'clean_shard*.npz')))
                         if int(Path(f).stem.replace('clean_shard', '')) != a.calib_shard])

    L, rows = [], []
    def PR(*x):
        s = ' '.join(str(i) for i in x); print(s); L.append(s)

    PR('=' * 108)
    PR('EVALUATION AT 180,000 SEEDED DOCUMENTS PER k')
    PR('=' * 108)
    PR(f'clean negatives : {len(Dc):,} documents (nothing inserted)')
    PR('')

    for tgt in [float(t) for t in a.targets.split(',')]:
        thr = np.nextafter(np.quantile(cal, 1.0 - tgt, axis=0), np.inf)
        fc = (Dc >= thr)
        nany_c = fc.sum(1)
        fcf = fc.astype(np.float32)

        PR('#' * 108)
        PR(f'#  MARKER THRESHOLD {tgt}')
        PR('#' * 108)

        for k in KS:
            files = sorted(glob.glob(str(SCORES / f'rephrased_k{k}_shard*.npz')))
            D = np.concatenate([np.load(f)['docmax'] for f in files])
            KI = np.concatenate([np.load(f)['key_index'] for f in files]).astype(np.int64)
            keytab = json.load(open(KEYS / f'keys_k{k}.json'))
            keys = np.zeros((keytab['n_keys'], 30), dtype=np.float32)
            for i, key in enumerate(keytab['keys']):
                keys[i, key] = 1.0
            nk, nd = len(keys), len(D)
            fs = (D >= thr)
            nany_s = fs.sum(1)

            # ---- seeded: overlap histograms, own-key separated from the rest ----
            tot = np.zeros(k + 1, dtype=np.int64)     # every (doc, key) pair
            own = np.zeros(k + 1, dtype=np.int64)     # doc vs its own key  -> TPR
            fsf = fs.astype(np.float32)
            for i in range(0, nd, CHUNK):
                ov = (fsf[i:i + CHUNK] @ keys.T).astype(np.int8)
                tot += np.bincount(ov.ravel(), minlength=k + 1)
                own += np.bincount(ov[np.arange(len(ov)), KI[i:i + CHUNK]], minlength=k + 1)
            mis = tot - own                            # doc vs every other key
            n_mis = nd * (nk - 1)
            assert mis.sum() == n_mis, 'misattribution pair count mismatch'

            # ---- clean: same overlap histogram against the same key table ----
            cl = np.zeros(k + 1, dtype=np.int64)
            for i in range(0, len(fcf), CHUNK):
                ov = (fcf[i:i + CHUNK] @ keys.T).astype(np.int8)
                cl += np.bincount(ov.ravel(), minlength=k + 1)
            n_cl = len(fcf) * nk

            s_own, s_mis, s_cl = suffix(own), suffix(mis), suffix(cl)
            att_s = np.bincount(nany_s, minlength=31); s_att_s = suffix(att_s)
            att_c = np.bincount(nany_c, minlength=31); s_att_c = suffix(att_c)

            PR('')
            PR(f'  k = {k}   ({nd:,} seeded docs, {nk:,} keys, {n_mis:,} cross-key pairs, '
               f'{n_cl:,} clean-key pairs)')
            PR(f'  {"m":>2} | {"CLEAN FPR":^23} | {"SEEDED TPR":^19} | {"MISATTRIBUTION":^19} | '
               f'{"PRECISION":^17}')
            PR(f'  {"":>2} | {"defender":>10} {"attacker":>11} | {"defender":>9} {"attacker":>8} | '
               f'{"defender":>9} {"attacker":>8} | {"defender":>8} {"attacker":>7}')
            for m in range(1, k + 1):
                cd = s_cl[m] / n_cl
                ca = s_att_c[m] / len(fcf)
                dT = s_own[m] / nd
                aT = s_att_s[m] / nd
                dX = s_mis[m] / n_mis
                aX = aT                       # key-blind rule: same on both populations
                # precision for a single-key query over clean + seeded
                rel = nd / nk                 # documents carrying the queried key
                for who, T_, X_, C_ in (('def', dT, dX, cd), ('att', aT, aX, ca)):
                    tp = T_ * rel
                    fp = X_ * (nd - rel) + C_ * len(fcf)
                    p = tp / (tp + fp) if tp + fp else 0.0
                    if who == 'def': dP = p
                    else: aP = p
                PR(f'  {m:2d} | {cd*100:9.5f}% {ca*100:10.5f}% | {dT*100:8.2f}% {aT*100:7.2f}% | '
                   f'{dX*100:8.4f}% {aX*100:7.2f}% | {dP*100:7.3f}% {aP*100:6.3f}%')
                rows.append(dict(threshold=tgt, k=k, m=m,
                                 clean_fpr_defender=cd, clean_fpr_attacker=ca,
                                 seeded_tpr_defender=dT, seeded_tpr_attacker=aT,
                                 seeded_fpr_defender=dX, seeded_fpr_attacker=aX,
                                 precision_defender=dP, precision_attacker=aP,
                                 n_seeded=nd, n_keys=nk, n_cross_pairs=int(n_mis),
                                 n_clean=len(fcf), docs_per_key=rel))
            # the key-blind rule must give TPR == misattribution, exactly
            for r in rows[-k:]:
                assert abs(r['seeded_tpr_attacker'] - r['seeded_fpr_attacker']) < 1e-12
        PR('')

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text('\n'.join(L))
    with open(Path(a.out).with_suffix('.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f'\nwrote {a.out} and .csv')


if __name__ == '__main__':
    main()
