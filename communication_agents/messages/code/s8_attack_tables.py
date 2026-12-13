#!/usr/bin/env python
"""Attack TPR tables from shipped files only (no message text, no GPU).

Reads, per set, the detector scores of the marked messages and of every attacked version
(workdir/step8_attacks/<set>/*_scores.npz), the per-message key K (from the attack metadata
<stage>.jsonl[.gz]), the step-5 thresholds and the unmarked vendor false-match rates
(results/step6/test_unmarked_metrics.json). Writes, for every threshold level and m, the TPR of
no attack and of each attack: the same numbers as the TPR sweep of s8_attack_report.py, without
the text-damage measures (which need the message texts).
  python code/s8_attack_tables.py [--sets eval_k9 eval_k7 eval_k5]  -> results/step8_attacks/attack_tables.md
"""
import argparse, gzip, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("COMM_MSG_DATA", os.path.join(ROOT, "workdir"))
STAGES = ["rephrase", "map_det005", "unmap_det005", "map_det05", "unmap_det05"]
LABEL = {"none": "no attack", "rephrase": "rephrase (no knowledge)", "map_det005": "mapping, attacker detects at 0.5%",
         "unmap_det005": "mapping 0.5% then reversal", "map_det05": "mapping, attacker detects at 5%",
         "unmap_det05": "mapping 5% then reversal"}


def jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["eval_k9", "eval_k7", "eval_k5"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "step8_attacks", "attack_tables.md"))
    a = ap.parse_args()
    T = json.load(open(os.path.join(DATA, "step5", "thresholds.json")))
    UM = json.load(open(os.path.join(ROOT, "results", "step6", "test_unmarked_metrics.json")))
    cid2i = {c: i for i, c in enumerate(T["cids"])}
    levels = [str(x) for x in T["targets"]]
    md = ["# Step 8 attacks: TPR per attack, from shipped scores", "",
          "TPR = share of kept marked messages with >= m of their own key's heads firing. Vendor FPR = unmarked test split.", ""]
    for s in a.sets:
        od = os.path.join(DATA, "step8_attacks", s)
        z0 = np.load(os.path.join(od, "marked_scores.npz")); slots = [str(x) for x in z0["slots"]]
        P = {"none": z0["P"]}
        meta = None
        for st in STAGES:
            fz = os.path.join(od, f"{st}_scores.npz")
            fj = next((f for f in (os.path.join(od, f"{st}.jsonl.gz"), os.path.join(od, f"{st}.jsonl")) if os.path.exists(f)), None)
            if os.path.exists(fz) and fj:
                z = np.load(fz); assert [str(x) for x in z["slots"]] == slots, st
                P[st] = z["P"]
                if meta is None: meta = {str(r["slot"]): r for r in jsonl(fj)}
        K = np.array([[cid2i[c] for c in meta[sl]["K"]] for sl in slots]); k = K.shape[1]
        md += [f"## {s} (k={k}): {len(slots):,} kept marked messages", "",
               "| threshold | m | vendor FPR | " + " | ".join(LABEL[x] for x in P) + " |",
               "|---|---|---|" + "---|" * len(P)]
        for lev in levels:
            thr = np.array(T["thresholds"][lev], np.float32)[None]
            h = {st: np.take_along_axis(p >= thr, K, 1).sum(1) for st, p in P.items()}
            for m in range(2, k + 1):
                v = UM["levels"][lev]["vendor"][str(k)][str(m)]
                vf = v[0]  # [estimate, CI low, CI high]
                md.append(f"| {float(lev) * 100:g}% | {m} | {100 * vf:.3f}% | " +
                          " | ".join(f"{100 * (h[st] >= m).mean():.1f}%" for st in P) + " |")
        md.append("")
    open(a.out, "w").write("\n".join(md) + "\n"); print("\n".join(md[:30]))


if __name__ == "__main__":
    main()
