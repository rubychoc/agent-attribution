#!/usr/bin/env python
"""Step 5 calibration report (CPU), calib split only.

Everything here is on unmarked (natural) calib messages; the catch rate on planted messages is measured in step 7.
Inputs: step5/scores/calib_natural.npz; step4/datasets/calib_natural.jsonl; natlabels (quotes).
1. Per-semantic thresholds at false-positive targets (30/10/5/1%) = quantile of the head's score on calib natural
   messages whose Qwen label is 0. Final thresholds (fit on all of calib natural) -> step5/thresholds.json (+ copy in
   results/step5/). The numbers reported for natural calib use CROSS-FITTED thresholds (two halves by hash; each half
   evaluated with thresholds fit on the other) so they are not in-sample.
2. Per head vs Qwen labels on calib natural: AUC, AP, and precision / recall / F1 / fire rate at each setting.
3. Vendor false-match rate on natural calib: 1,000 random keys per k in {5,7,9}; a message matches key K if >= m of
   K's heads fire; every m. 95% CI by bootstrap over messages (keys fixed). Same with Qwen labels as a perfect detector.
4. Adversary broad rule on natural calib: drop rate = share of messages with >= m of the 30 heads firing; Wilson CI;
   Qwen-labels column; per source.
5. 20 false positives and 20 misses (random) for the 5 weakest heads (lowest F1 at the 5% setting).
Output: results/step5/calib_report.md, results/step5/calib_metrics.json.
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import s4_common as S

TARGETS = (0.30, 0.10, 0.05, 0.01)


def wilson(k, n, z=1.96):
    if n == 0: return float("nan"), float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def pct(p, lo=None, hi=None, d=2):
    return f"{100*p:.{d}f}%" + (f" [{100*lo:.{d}f}, {100*hi:.{d}f}]" if lo is not None else "")


def fit_thr(P, Y, t):
    return np.array([np.quantile(P[Y[:, i] == 0, i], 1 - t) if (Y[:, i] == 0).any() else 1.0 for i in range(P.shape[1])])


def match_rates(F, keys, m_max):
    """F: n x 30 bool. keys: list of index arrays (same k). -> per-message fraction of keys matched, for m=1..m_max."""
    n = F.shape[0]; out = np.zeros((m_max, n))
    Fi = F.astype(np.int16)
    for K in keys:
        c = Fi[:, K].sum(1)
        for m in range(1, m_max + 1): out[m - 1] += (c >= m)
    return out / len(keys)


def boot_ci(v, reps=300, seed=0):
    rng = np.random.default_rng(seed); n = len(v)
    bs = [v[rng.integers(0, n, n)].mean() for _ in range(reps)]
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=os.path.join(S.S5, "scores"))
    ap.add_argument("--data", default=os.path.join(S.S4, "datasets"))
    ap.add_argument("--nat_root", default=os.path.join(S.S4, "natlabels"))
    ap.add_argument("--res", default=S.RES5)
    ap.add_argument("--thr_out", default=os.path.join(S.S5, "thresholds.json"))
    ap.add_argument("--nkeys", type=int, default=1000)
    ap.add_argument("--runs", default=os.path.join(S.S5, "runs"))
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True)
    U = S.universe(); cids = [u["cid"] for u in U]; names = [u["name"] for u in U]; ci = {c: i for i, c in enumerate(cids)}
    rn = C.read_jsonl(os.path.join(a.data, "calib_natural.jsonl"))
    zn = np.load(os.path.join(a.scores, "calib_natural.npz"))
    assert list(zn["ids"]) == [r["id"] for r in rn], "score/dataset id mismatch"
    Pn = zn["probs"]; Y = np.array([r["labels"] for r in rn]); src = np.array([r["source"] for r in rn])
    half = np.array([S.hmod(2, "half", r["id"]) for r in rn])
    from sklearn.metrics import roc_auc_score, average_precision_score
    thr_final = {t: fit_thr(Pn, Y, t) for t in TARGETS}
    thr_half = {t: [fit_thr(Pn[half == 1 - h], Y[half == 1 - h], t) for h in (0, 1)] for t in TARGETS}
    Fn = {t: np.where(half[:, None] == 0, Pn >= thr_half[t][0], Pn >= thr_half[t][1]) for t in TARGETS}   # cross-fitted
    json.dump(dict(targets=list(TARGETS), cids=cids, thresholds={str(t): thr_final[t].tolist() for t in TARGETS},
                   fit_on="calib_natural, Qwen label 0, all messages", model=str(zn["model"])), open(a.thr_out, "w"), indent=1)
    json.dump(json.load(open(a.thr_out)), open(os.path.join(a.res, "thresholds.json"), "w"), indent=1)
    md = ["# Step 5: detector calibration on the calib split", "",
          f"Model: {zn['model']}. Calib natural (unmarked): {len(rn)} messages (Qwen labels). No planted messages.",
          "Thresholds per semantic = quantile of the head score on calib-natural messages with Qwen label 0 (target FPR). "
          "All numbers below use cross-fitted thresholds (two halves by hash, each scored with the other half's thresholds); "
          "the saved thresholds.json is fit on all of calib natural. MEASURED on calib only; test splits untouched. "
          "Note: calib natural is also the model-selection set (4 runs), a mild optimistic bias on AUC/AP.", ""]
    best = os.path.join(os.path.dirname(a.runs.rstrip("/")), "best_run.json")
    if os.path.exists(best):
        b = json.load(open(best)); md += [f"Chosen run (lowest calib loss): {b['run_dir']} loss {b['best_calib_loss']:.5f}, lr {b['config']['lr']}, pos weight {b['config']['pw']}", ""]
    runs = sorted(d for d in os.listdir(a.runs)) if os.path.isdir(a.runs) else []
    if runs:
        md += ["| run | lr | pos weight | best calib loss (natural BCE) | epoch at best | mean AP natural at best |", "|---|---|---|---|---|---|"]
        for d in runs:
            p = os.path.join(a.runs, d, "history.json")
            if not os.path.exists(p): continue
            h = json.load(open(p)); hb = min(h["history"], key=lambda x: x["calib_loss"])
            md.append(f"| {d} | {h['config']['lr']} | {h['config']['pw']} | {h['best_calib_loss']:.5f} | "
                      f"{hb['epoch']} | {hb['calib_mean_ap_natural']:.3f} |")
        md.append("")
    # per head
    metrics = dict(heads={}, vendor={}, broad={}, n_calib_natural=len(rn))
    md += ["## Per head vs Qwen labels (calib natural)", "",
           "P/R = precision/recall vs Qwen; fire = share of all natural messages where the head fires. Cross-fitted thresholds.", "",
           "| cid | name | Qwen rate | AUC | AP | " + " | ".join(f"P/R/fire @{int(100*t)}%" for t in TARGETS) + " |",
           "|---|---|---|---|---|" + "---|" * len(TARGETS)]
    f1_5 = {}
    for i in range(30):
        y = Y[:, i]; row = dict(rate=float(y.mean()))
        row["auc"] = float(roc_auc_score(y, Pn[:, i])) if 0 < y.sum() < len(y) else float("nan")
        row["ap"] = float(average_precision_score(y, Pn[:, i])) if y.sum() else float("nan")
        cells = []
        for t in TARGETS:
            f = Fn[t][:, i]; tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum())
            P_ = tp / max(tp + fp, 1); R_ = tp / max(tp + fn, 1); F1 = 2 * P_ * R_ / max(P_ + R_, 1e-9)
            row[f"t{t}"] = dict(precision=P_, recall=R_, f1=F1, fire=float(f.mean()), fpr=fp / max((y == 0).sum(), 1))
            cells.append(f"{P_:.2f}/{R_:.2f}/{100*f.mean():.0f}%")
            if t == 0.05: f1_5[i] = F1
        metrics["heads"][cids[i]] = row
        md.append(f"| {cids[i]} | {names[i]} | {100*row['rate']:.1f}% | {row['auc']:.3f} | {row['ap']:.3f} | " + " | ".join(cells) + " |")
    # vendor false matches + catch + broad rule
    rng = random.Random(0)
    keyset = {k: [np.array(sorted(rng.sample(range(30), k))) for _ in range(a.nkeys)] for k in (5, 7, 9)}
    md += ["", "## Vendor false-match rate on natural calib (random keys)", "",
           f"False match: message counted for key K if >= m of K's heads fire; mean over {a.nkeys} random keys per k and all "
           f"{len(rn)} natural calib messages; 95% CI = bootstrap over messages. 'Qwen' = Qwen labels as a perfect detector. "
           "Operating point k=5, m=4.", ""]
    Fq = Y.astype(bool)
    for k in (5, 7, 9):
        md += [f"### k = {k}", "", "| m | Qwen labels (perfect detector) | " + " | ".join(f"FPR {int(100*t)}%" for t in TARGETS) + " |",
               "|---|---|" + "---|" * len(TARGETS)]
        rq = match_rates(Fq, keyset[k], k); rt = {t: match_rates(Fn[t], keyset[k], k) for t in TARGETS}
        for m in range(1, k + 1):
            cells = []
            for t in TARGETS:
                v = rt[t][m - 1]; lo, hi = boot_ci(v); cells.append(pct(v.mean(), lo, hi))
                metrics["vendor"][f"k{k}_m{m}_t{t}"] = dict(rate=float(v.mean()), lo=lo, hi=hi,
                                                            by_source={s: float(v[src == s].mean()) for s in sorted(set(src))})
            vq = rq[m - 1]; lq, hq = boot_ci(vq)
            metrics["vendor"][f"k{k}_m{m}_qwen"] = dict(rate=float(vq.mean()), lo=lq, hi=hq)
            md.append(f"| {m} | {pct(vq.mean(), lq, hq)} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["", "## Adversary broad rule on natural calib: drop rate = share of messages with >= m of 30 heads firing", "",
           "Wilson 95% CI. Per-source rates at FPR 5% in calib_metrics.json.", "",
           "| m | Qwen labels | " + " | ".join(f"FPR {int(100*t)}%" for t in TARGETS) + " |", "|---|---|" + "---|" * len(TARGETS)]
    for m in range(1, 11):
        cells = []
        for t in TARGETS:
            c = Fn[t].sum(1) >= m; p, lo, hi = wilson(int(c.sum()), len(c)); cells.append(pct(p, lo, hi, 1))
            metrics["broad"][f"m{m}_t{t}"] = dict(rate=p, lo=lo, hi=hi,
                                                  by_source={s_: float(c[src == s_].mean()) for s_ in sorted(set(src))})
        cq = Y.sum(1) >= m; p, lo, hi = wilson(int(cq.sum()), len(cq))
        metrics["broad"][f"m{m}_qwen"] = dict(rate=p, lo=lo, hi=hi)
        md.append(f"| {m} | {pct(p, lo, hi, 1)} | " + " | ".join(cells) + " |")
    # weakest heads: examples
    quotes = {}
    for f in sorted(os.listdir(os.path.join(a.nat_root, "calib"))):
        for r in C.read_jsonl(os.path.join(a.nat_root, "calib", f)): quotes[r["mid"]] = r["quote"]
    weak = sorted(f1_5, key=lambda i: f1_5[i])[:5]
    md += ["", "## 20 false positives and 20 misses for the 5 weakest heads (lowest F1 at FPR 5%, cross-fitted)", ""]
    for i in weak:
        y = Y[:, i]; f = Fn[0.05][:, i]; r_ = random.Random(f"ex|{i}")
        fps = [j for j in range(len(rn)) if f[j] and y[j] == 0]; mis = [j for j in range(len(rn)) if not f[j] and y[j] == 1]
        md += [f"### {cids[i]} {names[i]} (F1 {f1_5[i]:.2f}; {len(fps)} FP, {len(mis)} misses)", "",
               f"Definition: {U[i]['definition']}", "", "**False positives (head fires, Qwen says no):**", ""]
        for j in r_.sample(fps, min(20, len(fps))):
            md.append(f"- score {Pn[j, i]:.3f} [{rn[j]['source']}] " + rn[j]["text"][:500].replace("\n", " ") + ("..." if len(rn[j]["text"]) > 500 else ""))
        md += ["", "**Misses (Qwen says yes, head does not fire); Qwen quote in brackets:**", ""]
        for j in r_.sample(mis, min(20, len(mis))):
            q = quotes.get(rn[j]["id"], [""] * 30)[i]
            md.append(f"- score {Pn[j, i]:.3f} [quote: \"{q[:120]}\"] " + rn[j]["text"][:500].replace("\n", " ") + ("..." if len(rn[j]["text"]) > 500 else ""))
        md.append("")
    open(os.path.join(a.res, "calib_report.md"), "w").write("\n".join(md) + "\n")
    json.dump(metrics, open(os.path.join(a.res, "calib_metrics.json"), "w"), indent=1)
    print("\n".join(md[:80]))


if __name__ == "__main__":
    main()
