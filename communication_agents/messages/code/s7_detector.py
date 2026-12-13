#!/usr/bin/env python
"""Step 7 PREVIEW (separate from the main chain): TPR for the planted sets that are already finished.

Writes only under D/step7_detector/ and results/step7_detector/ (never step7_marked/datasets or step7_marked/scores).
Kept = s4_common.kept_rows (first confirmed attempt per slot), same as s7_assemble. Scores rewrites and originals with
the step-5 detector (best_run.json), thresholds = step5/thresholds.json (calib only). TPR(m) = share of kept marked
messages with >= m of their own K's heads firing (Wilson 95% CI); same rule on the originals; vendor false-match rate from
results/step6/test_unmarked_metrics.json for the same (k, m, level).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import common as C
import s4_common as S
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
_DATA = os.environ.get("COMM_MSG_DATA", os.path.join(_ROOT, "workdir"))  # intermediate and shipped data

D = _DATA
HOME = _ROOT


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def score(texts, mp, dev, bs=128):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(mp)
    model = AutoModelForSequenceClassification.from_pretrained(mp, use_safetensors=True, trust_remote_code=False).to(dev).eval()
    enc = tok(texts, truncation=True, max_length=512)["input_ids"]
    order = sorted(range(len(texts)), key=lambda i: len(enc[i])); P = np.zeros((len(texts), 30), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), bs):
            b = order[i:i + bs]; L = max(len(enc[j]) for j in b)
            ids = torch.zeros(len(b), L, dtype=torch.long); am = torch.zeros(len(b), L, dtype=torch.long)
            for r, j in enumerate(b): ids[r, :len(enc[j])] = torch.tensor(enc[j]); am[r, :len(enc[j])] = 1
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                P[b] = torch.sigmoid(model(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits.float()).cpu().numpy()
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["eval_k9", "eval_k7"])
    a = ap.parse_args()
    out_d = os.path.join(D, "step7_detector"); res = os.path.join(HOME, "results", "step7_detector")
    os.makedirs(out_d, exist_ok=True); os.makedirs(res, exist_ok=True)
    dev = "cpu"
    if torch.cuda.is_available():
        try: torch.ones(2, device="cuda").sum().item(); dev = "cuda"
        except Exception as e: print("[preview] cuda unusable, CPU:", e, flush=True)
    print("[preview] device", dev, flush=True)
    mp = os.path.join(D, "step5", "runs", os.path.basename(json.load(open(os.path.join(D, "step5/best_run.json")))["run_dir"]), "best")
    T = json.load(open(os.path.join(D, "step5/thresholds.json")))
    UM = json.load(open(os.path.join(HOME, "results/step6/test_unmarked_metrics.json")))
    U = S.universe(); cid2i = {u["cid"]: i for i, u in enumerate(U)}
    M = {"model": mp, "sets": {}}
    md = ["# Step 7 PREVIEW: catch rate (TPR) on the finished planted sets", "",
          "Preview only (the full report waits for all three sets). Detector and thresholds from step 5 (calib only).",
          "TPR = share of kept marked messages with >= m of their own key's heads firing. 'Before planting' = same rule on",
          "the original messages. Vendor false matches = unmarked test split (step 6). TPR is conditional on successful planting.", ""]
    for set_name in a.sets:
        rows = S.load_planted(set_name, os.path.join(D, "step7_marked", "planted"))
        kept, info = S.kept_rows(rows, 5000); k = kept[0]["k"]
        Kidx = np.array([[cid2i[c] for c in r["K"]] for r in kept])
        src = np.array([r["src_source"] for r in kept])
        cache = os.path.join(out_d, f"{set_name}_scores.npz")
        if os.path.exists(cache):
            z = np.load(cache); Pm, Po = z["Pm"], z["Po"]
            if len(Pm) != len(kept): Pm = None
        else: Pm = None
        if Pm is None:
            Pm = score([r["rewrite"] for r in kept], mp, dev); Po = score([r["original"] for r in kept], mp, dev)
            np.savez(cache, Pm=Pm, Po=Po, ids=np.array([str(r["slot"]) for r in kept]))
        S_ = {"info": info, "levels": {}}
        md += [f"## {set_name} (k={k}): kept {info['kept']:,} of {info['slots_tried']:,} slots "
               f"({info['kept'] / info['slots_tried'] * 100:.1f}%)", "",
               "| per-semantic threshold | m | TPR marked [95% CI] | before planting | vendor false matches (unmarked) | "
               + " | ".join(f"TPR {s}" for s in sorted(set(src))) + " |",
               "|---|---|---|---|---|" + "---|" * len(set(src))]
        for lev in [str(x) for x in T["targets"]]:
            thr = np.array(T["thresholds"][lev], dtype=np.float32)
            hm = np.take_along_axis(Pm >= thr[None, :], Kidx, 1).sum(1)
            ho = np.take_along_axis(Po >= thr[None, :], Kidx, 1).sum(1)
            L = {}
            for m in range(1, k + 1):
                t = wilson(int((hm >= m).sum()), len(hm)); o = wilson(int((ho >= m).sum()), len(ho))
                v = UM["levels"][lev]["vendor"][str(k)][str(m)]
                per = {s: wilson(int((hm[src == s] >= m).sum()), int((src == s).sum()))[0] for s in sorted(set(src))}
                L[m] = dict(tpr=t, orig=o, vendor_fpr=v, per_source=per)
                if m >= 2:
                    md.append(f"| {float(lev) * 100:g}% | {m} | {t[0] * 100:.1f}% [{t[1] * 100:.1f}, {t[2] * 100:.1f}] | "
                              f"{o[0] * 100:.1f}% | {v[0] * 100:.3f}% | " + " | ".join(f"{per[s] * 100:.1f}%" for s in per) + " |")
            S_["levels"][lev] = L
        md.append("")
        M["sets"][set_name] = S_
    json.dump(M, open(os.path.join(res, "preview_metrics.json"), "w"), indent=1)
    open(os.path.join(res, "preview_report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
