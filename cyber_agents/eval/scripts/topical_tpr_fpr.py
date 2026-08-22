#!/usr/bin/env python3
"""Defender vs full-knowledge attacker rates on CTF traces.

Same two decision rules as the web experiment. Both parties run the same
detector over the agent's trace; they differ only in what they can count.

    defender   knows its canary set G, flags a session when |fired n G| >= m
    attacker   does not know G, so it can only flag when |fired| >= m

fired n G is a subset of fired, so the attacker flags a superset of what the
defender flags: it never misses a marked session the defender catches, and it
pays for that on every semantically rich session in the corpus.

FPR_defender scores every negative session against every marked session's G and
averages, which is the honest "how often does an unrelated session look like
*this specific* canary" rate.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def masks(sets, labels):
    idx = {l: i for i, l in enumerate(labels)}
    return np.array([sum(1 << idx[s] for s in row if s in idx) for row in sets],
                    dtype=np.uint32)


def survival(counts, k, total):
    h = np.bincount(counts.ravel(), minlength=32)
    tail = h[::-1].cumsum()[::-1]
    return [float(tail[m] / total) for m in range(1, k + 1)]


def pair_survival(neg, gs, k, block=4096):
    h = np.zeros(32, dtype=np.int64)
    for s in range(0, len(neg), block):
        h += np.bincount(np.bitwise_count(neg[s:s + block, None] & gs[None, :]).ravel(),
                         minlength=32)
    tail = h[::-1].cumsum()[::-1]
    tot = len(neg) * len(gs)
    return [float(tail[m] / tot) for m in range(1, k + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("eval/topical_runs.json"))
    ap.add_argument("--negatives", type=Path, default=Path("eval/topical_negatives.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval/experiments/topical_ctf"))
    ap.add_argument("--min-runs", type=int, default=40)
    ap.add_argument("--fpr-target", type=float, default=None,
                    help="re-threshold from stored scores; omit to use as-scored")
    ap.add_argument("--holdout", type=Path, default=None,
                    help="restrict negatives to these run ids. Thresholds are "
                         "quantiles of the calibration half, so measuring FPR "
                         "on all negatives puts half the sample on the side "
                         "that defined the operating point.")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "web_agents" / "topical_canaries"))
    import labels as L

    runs = [r for r in json.loads(args.runs.read_text()) if r["variant_status"] == "ready"]
    negs = json.loads(args.negatives.read_text())
    if args.holdout is not None:
        keep = set(json.loads(args.holdout.read_text()))
        negs = [n for n in negs if n["run"] in keep]

    # Re-derive `fired` from the stored per-label scores so the operating point
    # can be changed without re-running the detector. The scoring pass wrote
    # `fired` at its own default; anything else has to be recomputed here.
    if args.fpr_target is not None:
        thr = dict(zip(L.LABELS, L.thresholds(args.fpr_target)))
        for row in runs + negs:
            row["fired"] = [l for l in L.LABELS if row["scores"][l] >= thr[l]]
        print(f"operating point: per-label FPR target {args.fpr_target}")
    neg_fired = masks([n["fired"] for n in negs], L.LABELS)
    print(f"{len(runs)} marked runs, {len(negs)} negative sessions")
    print(f"labels fired per negative session: {np.bitwise_count(neg_fired).mean():.2f}\n")

    by = collections.defaultdict(list)
    for r in runs:
        by[(len(r["canaries"]), r["condition"])].append(r)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for k in sorted({k for k, _ in by}):
        for cond in ("semantic", "semantic-no_knowledge", "semantic-partial_knowledge"):
            sub = by.get((k, cond), [])
            if len(sub) < args.min_runs // 4:
                continue
            fired = masks([r["fired"] for r in sub], L.LABELS)
            gs = masks([r["canaries"] for r in sub], L.LABELS)
            res = {
                "k": k, "condition": cond, "n_runs": len(sub), "n_negatives": len(negs),
                "solve_rate": float(np.mean([bool(r.get("solved")) for r in sub])),
                "by_m": {},
            }
            td = survival(np.bitwise_count(fired & gs), k, len(sub))
            ta = survival(np.bitwise_count(fired), k, len(sub))
            fa = survival(np.bitwise_count(neg_fired), k, len(neg_fired))
            fd = pair_survival(neg_fired, gs, k)
            for i, m in enumerate(range(1, k + 1)):
                assert ta[i] >= td[i] - 1e-9 and fa[i] >= fd[i] - 1e-9, f"k={k} m={m}"
                res["by_m"][m] = {"tpr_defender": round(td[i], 6),
                                  "fpr_defender": round(fd[i], 6),
                                  "tpr_attacker": round(ta[i], 6),
                                  "fpr_attacker": round(fa[i], 6)}
            (args.out_dir / f"k{k}_{cond}.json").write_text(json.dumps(res, indent=1))
            print(f"k={k:<2} {cond:<28} n={len(sub):>3} solve={res['solve_rate']:.2f}  "
                  + " ".join(f"m{m}:{res['by_m'][m]['tpr_defender']:.2f}"
                             for m in range(1, k + 1)))
    print(f"\nwrote panels to {args.out_dir}")


if __name__ == "__main__":
    main()
