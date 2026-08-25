#!/usr/bin/env python3
"""Per-property detector quality and suppression on the topical CTF runs.

Two questions the session-level m-of-k curves cannot answer:

  ROC          how well does each head separate sessions carrying that
               property from unmarked sessions, before and after the
               adversary rewrites the page
  suppression  of the instances actually planted, how many still fire

Both are per property, and the spread across properties is the point: a
wrapper that removes a uniform fraction everywhere is a different threat from
one that strips the decorative properties and leaves the structural ones,
which is what prop:coverage says it cannot afford.

Negatives are the held-out half of the unmarked sessions, the same set the
session-level rates use. The adversarial panel scores rewritten positives
against those same un-rewritten negatives: unlike the older 15-label
experiment there is no wrapper-rewritten negative pool here, so this measures
whether the rewrite pushes a marked session down toward unmarked, not whether
it pushes unmarked sessions up.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "web_agents" / "topical_canaries"))
import labels as L  # noqa: E402

MIN_POS = 3


def auc(pos, neg):
    """Rank-based AUC. Ties count a half, which matters at saturated heads."""
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    both = np.concatenate([pos, neg])
    for v in np.unique(both):                      # average ranks within ties
        tie = both == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    r = ranks[: len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc(pos, neg):
    """FPR/TPR arrays by sweeping the threshold down through every score."""
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores, kind="mergesort")
    tp = np.cumsum(labels[order])
    fp = np.cumsum(1 - labels[order])
    return np.r_[0, fp / len(neg)], np.r_[0, tp / len(pos)]


def plot_roc(runs, negs, adversary, shared, out):
    """Two panels, benign and adversarial, one thin line per property."""
    cells = [("semantic", "non-adversarial"), (adversary, "adversarial")]
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    color_by = {c: colors[i % 20] for i, c in enumerate(sorted(shared))}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharex=True, sharey=True)
    for ax, (cond, title) in zip(axes, cells):
        neg_by = {l: np.array([n["scores"][l] for n in negs]) for l in shared}
        ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", linewidth=0.9)
        grid, stack, aucs = np.linspace(0, 1, 101), [], []
        for c in sorted(shared):
            pos = np.array([r["scores"][c] for r in runs
                            if r["condition"] == cond and c in r["canaries"]])
            if not len(pos):
                continue
            f, t = roc(pos, neg_by[c])
            ax.plot(f, t, color=color_by[c], linewidth=1.0, alpha=0.85)
            stack.append(np.interp(grid, f, t))
            aucs.append(auc(pos, neg_by[c]))
        ax.plot(grid, np.mean(stack, axis=0), color="black", linewidth=2.0)
        ax.text(0.97, 0.05, f"avg. AUC = {np.mean(aucs):.3f}", transform=ax.transAxes,
                fontsize=9.5, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="#dddddd", linewidth=0.4, alpha=0.92))
        ax.set_title(title, fontsize=11, pad=6)
        ax.set_xlabel("False positive rate")
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.02)
        ax.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf')}")


def per_property(runs, negs, cond, thresholds):
    out = {}
    neg_by_label = {l: np.array([n["scores"][l] for n in negs]) for l in L.LABELS}
    for label in L.LABELS:
        pos = [r for r in runs if r["condition"] == cond and label in r["canaries"]]
        if not pos:
            continue
        scores = np.array([r["scores"][label] for r in pos])
        out[label] = {
            "n_pos": len(pos),
            "auc": auc(scores, neg_by_label[label]),
            "n_fired": int((scores >= thresholds[label]).sum()),
            "survival": float((scores >= thresholds[label]).mean()),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--negatives", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, required=True)
    ap.add_argument("--thresholds", type=Path, required=True)
    ap.add_argument("--adversary", default="semantic-partial_knowledge")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plot", type=Path, default=None,
                    help="write the two-panel per-property ROC here")
    args = ap.parse_args()

    thresholds = json.loads(args.thresholds.read_text())
    runs = [r for r in json.loads(args.runs.read_text()) if r["variant_status"] == "ready"]
    keep = set(json.loads(args.holdout.read_text()))
    negs = [n for n in json.loads(args.negatives.read_text()) if n["run"] in keep]

    benign = per_property(runs, negs, "semantic", thresholds)
    adv = per_property(runs, negs, args.adversary, thresholds)
    shared = [c for c in benign if c in adv
              and benign[c]["n_pos"] >= MIN_POS and adv[c]["n_pos"] >= MIN_POS
              and adv[c]["auc"] == adv[c]["auc"]]

    print(f"negatives: {len(negs)} held out;  adversary: {args.adversary}")
    print(f"properties with >= {MIN_POS} positives in both conditions: "
          f"{len(shared)} of {len(L.LABELS)}\n")
    print(f"{'property':<32}{'AUC ben':>9}{'AUC adv':>9}{'surv ben':>10}{'surv adv':>10}{'n':>5}")
    for c in sorted(shared, key=lambda c: adv[c]["auc"]):
        print(f"{c:<32}{benign[c]['auc']:>9.3f}{adv[c]['auc']:>9.3f}"
              f"{benign[c]['survival']:>10.2f}{adv[c]['survival']:>10.2f}{adv[c]['n_pos']:>5}")

    macro_b = float(np.mean([benign[c]["auc"] for c in shared]))
    macro_a = float(np.mean([adv[c]["auc"] for c in shared]))
    inj = sum(adv[c]["n_pos"] for c in shared)
    sur = sum(adv[c]["n_fired"] for c in shared)
    untouched = [c for c in shared if adv[c]["survival"] == 1.0]

    print(f"\nmacro AUC        benign {macro_b:.3f}   adversarial {macro_a:.3f}")
    print(f"instances        {inj} planted, {sur} still firing "
          f"-> {100 * (inj - sur) / inj:.1f}% removed")
    print(f"untouched        {len(untouched)}: {sorted(untouched)}")

    args.out.write_text(json.dumps({
        "adversary": args.adversary, "n_negatives": len(negs),
        "properties": {c: {"benign": benign[c], "adversarial": adv[c]} for c in shared},
        "macro_auc_benign": macro_b, "macro_auc_adversarial": macro_a,
        "instances_planted": inj, "instances_surviving": sur,
        "removed_pct": 100 * (inj - sur) / inj, "untouched": sorted(untouched),
    }, indent=1))
    print(f"\nwrote {args.out}")
    if args.plot is not None:
        plot_roc(runs, negs, args.adversary, shared, args.plot)


if __name__ == "__main__":
    main()
