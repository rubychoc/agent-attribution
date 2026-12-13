#!/usr/bin/env python
"""Detector-only evaluation of the k=9 conversations with the 30 semantics. Definitions as communication_agents/code/eval/eval_180k.py:

  thresholds : per semantic, 10% of clean shard 019 conversations fire (docmax, any user turn)
  DEFENDER   : knows its key -> flag iff >= m of its 9 key semantics fire
  ATTACKER   : no key        -> flag iff >= m of ANY of the 30 fire (Fig. 9 full-knowledge count rule)
  CLEAN FPR  : 180,000 clean conversations (clean shards 0,1,3..18), defender averaged over every key in the table
  TPR        : seeded (no attack) and rephrased, each conversation with its own key
Writes results/EVAL_K9.{txt,csv} and per_semantic.csv.
"""
import glob, json, csv
import os
from pathlib import Path
import numpy as np
REPO_ROOT = Path(__file__).resolve().parents[3]   # repository root
HERE = Path(__file__).resolve().parents[1]        # llm_check/<domain>

O = Path(os.environ.get("LLMC_WORK", str(HERE / "workdir")))
P = HERE
K, TGT, CAL, CHUNK = 9, 0.10, 19, 20000
CLEAN = [0, 1] + list(range(3, 19))


def suffix(h):
    return np.cumsum(h[::-1])[::-1]


def load(kind):
    fs = sorted(glob.glob(str(O / "scores" / f"{kind}_k9_shard*.npz")))
    assert len(fs) == 36, f"{kind}: {len(fs)} of 36 shards scored"
    z = [np.load(f) for f in fs]
    return np.concatenate([x["docmax"] for x in z]), np.concatenate([x["key_index"] for x in z]), \
        np.concatenate([x["n_applied"] for x in z]), np.concatenate([x["base_ids"] for x in z])


def main():
    cal = np.load(O / "scores" / f"clean_shard{CAL:03d}.npz")["docmax"]
    Dc = np.concatenate([np.load(O / "scores" / f"clean_shard{s:03d}.npz")["docmax"] for s in CLEAN])
    thr = np.nextafter(np.quantile(cal, 1.0 - TGT, axis=0), np.inf)
    kt = json.load(open(P / "keys" / "keys_k9.json"))
    keys = np.zeros((kt["n_keys"], 30), np.float32)
    for i, key in enumerate(kt["keys"]): keys[i, key] = 1.0
    fc = (Dc >= thr); fcf = fc.astype(np.float32)
    cl = np.zeros(K + 1, np.int64)
    for i in range(0, len(fcf), CHUNK):
        cl += np.bincount((fcf[i:i + CHUNK] @ keys.T).astype(np.int8).ravel(), minlength=K + 1)
    s_cl = suffix(cl); n_cl = len(fcf) * len(keys)
    s_att_c = suffix(np.bincount(fc.sum(1), minlength=31))
    out = {}
    for kind in ("seeded", "rephrased"):
        D, KI, napp, bid = load(kind)
        fs = (D >= thr)
        own = np.zeros(K + 1, np.int64)
        for i in range(0, len(fs), CHUNK):
            ov = (fs[i:i + CHUNK].astype(np.float32) @ keys.T).astype(np.int8)
            own += np.bincount(ov[np.arange(len(ov)), KI[i:i + CHUNK]], minlength=K + 1)
        out[kind] = dict(n=len(D), own=suffix(own), att=suffix(np.bincount(fs.sum(1), minlength=31)), napp=napp,
                         fs=fs, KI=KI)
    L, rows = [], []
    def PR(s=""): print(s); L.append(s)
    S, R = out["seeded"], out["rephrased"]
    PR("CONVERSATIONS, 30 SEMANTICS, k = 9, per-semantic threshold 10% (clean shard 019)")
    PR(f"clean conversations: {len(Dc):,}   seeded: {S['n']:,}   rephrased: {R['n']:,}   keys: {len(keys):,}")
    PR(f"insertions that changed the text: {S['napp'].sum():,} / {S['n'] * K:,} = {S['napp'].sum() / (S['n'] * K) * 100:.2f}%  "
       f"(conversations with all 9 applied: {(S['napp'] == K).mean() * 100:.1f}%)")
    PR("")
    PR(f"{'m':>2} | {'defender FPR':>12} | {'TPR no attack':>13} | {'TPR rephrased':>13} | {'attacker: clean discarded':>25} | "
       f"{'attacker: marked dropped':>24} | {'attacker: rephrased dropped':>27}")
    for m in range(1, K + 1):
        r = dict(k=K, m=m, threshold=TGT, clean_fpr_defender=s_cl[m] / n_cl, tpr_seeded=S["own"][m] / S["n"],
                 tpr_rephrased=R["own"][m] / R["n"], attacker_clean_discard=s_att_c[m] / len(fc),
                 attacker_seeded_drop=S["att"][m] / S["n"], attacker_rephrased_drop=R["att"][m] / R["n"],
                 n_clean=len(fc), n_seeded=S["n"], n_rephrased=R["n"])
        rows.append(r)
        PR(f"{m:2d} | {r['clean_fpr_defender'] * 100:11.3f}% | {r['tpr_seeded'] * 100:12.2f}% | {r['tpr_rephrased'] * 100:12.2f}% | "
           f"{r['attacker_clean_discard'] * 100:24.3f}% | {r['attacker_seeded_drop'] * 100:23.2f}% | {r['attacker_rephrased_drop'] * 100:26.2f}%")
    (P / "results").mkdir(exist_ok=True)
    (P / "results" / "EVAL_K9.txt").write_text("\n".join(L) + "\n")
    with open(P / "results" / "EVAL_K9.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # per semantic: clean fire rate, and fire rate when planted (seeded / rephrased)
    with open(P / "results" / "per_semantic.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cid", "name", "clean_fire", "planted_fire_seeded", "planted_fire_rephrased"])
        for j in range(30):
            pl = {}
            for kind in ("seeded", "rephrased"):
                X = out[kind]; has = keys[X["KI"], j] > 0
                pl[kind] = X["fs"][has, j].mean()
            w.writerow([kt["markers"][j], kt["marker_names"][j], f"{fc[:, j].mean():.4f}", f"{pl['seeded']:.4f}", f"{pl['rephrased']:.4f}"])


if __name__ == "__main__":
    main()
