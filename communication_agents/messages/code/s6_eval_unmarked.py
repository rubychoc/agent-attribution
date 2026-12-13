#!/usr/bin/env python
"""Step 6: vendor false matches and the full-knowledge adversary's drop rate on the unmarked test split.

Inputs: step6/scores/test_unmarked.npz (s5_score.py output) and step5/thresholds.json (fit on calib only; the test split
was never used for any choice). For each per-semantic threshold level (30/10/5/1% FPR on calib):
  - vendor false-match rate: share of test messages where >= m of key K's heads fire, mean over random keys
    (1,000 distinct keys per k, seed 0), k in {5,7,9}, every m; 95% CI by bootstrap over messages (200 resamples);
  - adversary broad rule: share of test messages with >= m of the 30 heads firing (Wilson 95% CI), overall and per source.
Writes results/step6/test_unmarked_report.md and test_unmarked_metrics.json.
"""
import argparse, json, os
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
_DATA = os.environ.get("COMM_MSG_DATA", os.path.join(_ROOT, "workdir"))  # intermediate and shipped data

D = _DATA
RES = _ROOT + "/results/step6"


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def keys_for(k, n_sem=30, nkeys=1000, seed=0):
    rng = np.random.default_rng(seed + k); seen, out = set(), []
    while len(out) < nkeys:
        K = tuple(sorted(rng.choice(n_sem, k, replace=False).tolist()))
        if K not in seen: seen.add(K); out.append(K)
    return out


def vendor_fpr(F, k, nkeys, nboot, rng):
    """F: n x 30 bool. Returns per m: mean, lo, hi (mean over keys; CI by bootstrap over messages)."""
    keys = keys_for(k, F.shape[1], nkeys)
    # counts[m-1] per message = number of keys for which the message has >= m hits
    n = F.shape[0]; hits_ge = np.zeros((k, n), dtype=np.int32)
    Fi = F.astype(np.int8)
    for K in keys:
        c = Fi[:, list(K)].sum(1)
        for m in range(1, k + 1): hits_ge[m - 1] += (c >= m)
    per_msg = hits_ge / len(keys)                     # k x n: share of keys that falsely match the message
    out = {}
    for m in range(1, k + 1):
        v = per_msg[m - 1]; mean = float(v.mean())
        bs = [float(v[rng.integers(0, n, n)].mean()) for _ in range(nboot)]
        out[m] = (mean, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=os.path.join(D, "step6/scores/test_unmarked.npz"))
    ap.add_argument("--split", default=os.path.join(D, "data/splits/test_unmarked.jsonl"))
    ap.add_argument("--thr", default=os.path.join(D, "step5/thresholds.json"))
    ap.add_argument("--nkeys", type=int, default=1000)
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--res", default=RES)
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True)
    z = np.load(a.scores, allow_pickle=True); ids = [str(i) for i in z["ids"]]; P = z["probs"].astype(np.float32)
    T = json.load(open(a.thr))
    src = {}
    for l in open(a.split):
        r = json.loads(l); src[str(r.get("id"))] = r["source"]
    S = np.array([src[i] for i in ids]); sources = sorted(set(S.tolist()))
    n = len(ids); assert P.shape == (n, 30), P.shape
    rng = np.random.default_rng(0)
    M = {"n_messages": n, "per_source_n": {s: int((S == s).sum()) for s in sources}, "model": str(z["model"]) if "model" in z else T.get("model"),
         "thresholds_fit_on": T["fit_on"], "levels": {}}
    srcdesc = ", ".join(s + " " + format(M["per_source_n"][s], ",") for s in sources)
    md = ["# Step 6: unmarked test split (no attack, and the full-knowledge adversary's broad rule)", "",
          f"Test unmarked: {n:,} messages ({srcdesc}). "
          f"Detector {M['model']}. Per-semantic thresholds from step5/thresholds.json, fit on the calib split only "
          f"({T['fit_on']}); the test split was not used for any choice.",
          f"Vendor false match: >= m of key K's heads fire; mean over {a.nkeys} random keys per k; 95% CI = bootstrap over messages ({a.nboot}).",
          "Adversary broad rule: drop a message if >= m of the 30 heads fire; Wilson 95% CI.", ""]
    for lev in [str(x) for x in T["targets"]]:
        thr = np.array(T["thresholds"][lev], dtype=np.float32); F = P >= thr[None, :]
        L = {"fire_rate_per_head": F.mean(0).round(4).tolist(), "mean_heads_firing": float(F.sum(1).mean()), "vendor": {}, "adversary": {}}
        md += [f"## Per-semantic threshold at {float(lev) * 100:g}% FPR (calib)", "",
               f"Mean heads firing per message: {L['mean_heads_firing']:.2f} of 30.", ""]
        for k in (5, 7, 9):
            v = vendor_fpr(F, k, a.nkeys, a.nboot, rng); L["vendor"][k] = {m: list(x) for m, x in v.items()}
        cnt = F.sum(1)
        for m in range(1, 11):
            L["adversary"][m] = {"all": list(wilson(int((cnt >= m).sum()), n)),
                                 **{s: list(wilson(int((cnt[S == s] >= m).sum()), int((S == s).sum()))) for s in sources}}
        md += ["| k | m | vendor false matches [95% CI] | adversary drops (>= m of 30) [95% CI] | " + " | ".join(f"drop {s}" for s in sources) + " |",
               "|---|---|---|---|" + "---|" * len(sources)]
        for k in (5, 7, 9):
            for m in range(2, k + 1):
                mean, lo, hi = L["vendor"][k][m]; ad = L["adversary"].get(m)
                adtxt = f"{ad['all'][0] * 100:.1f}% [{ad['all'][1] * 100:.1f}, {ad['all'][2] * 100:.1f}]" if ad else "-"
                per = " | ".join(f"{ad[s][0] * 100:.1f}%" for s in sources) if ad else " | ".join("-" for _ in sources)
                md.append(f"| {k} | {m} | {mean * 100:.3f}% [{lo * 100:.3f}, {hi * 100:.3f}] | {adtxt} | {per} |")
        md.append("")
        M["levels"][lev] = L
    # headline: planned operating point k=5, m=4
    md += ["## Planned operating point k=5, m=4", "", "| per-semantic threshold | vendor false matches | adversary drops normal |", "|---|---|---|"]
    for lev, L in M["levels"].items():
        v = L["vendor"][5][4]; ad = L["adversary"][4]["all"]
        md.append(f"| {float(lev) * 100:g}% | {v[0] * 100:.3f}% [{v[1] * 100:.3f}, {v[2] * 100:.3f}] | {ad[0] * 100:.1f}% [{ad[1] * 100:.1f}, {ad[2] * 100:.1f}] |")
    json.dump(M, open(os.path.join(a.res, "test_unmarked_metrics.json"), "w"), indent=1)
    open(os.path.join(a.res, "test_unmarked_report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[-8:]))


if __name__ == "__main__":
    main()
