#!/usr/bin/env python3
"""Communication panels of the two main-text figures.

  communications_rephrase.pdf   Fig. malicious-rephrasing, panel (b), k=5
      TPR (no attack)          EVAL_180K.csv      seeded_tpr_defender
      TPR (no knowledge)       EVAL_REPHRASE.csv  seeded_tpr_defender
      TPR (partial knowledge)  EVAL_MAPPING.csv   evasion_tpr_K
      FPR (no attack)          EVAL_180K.csv      clean_fpr_defender

  tpr_fpr_before_k9.pdf         Fig. malicious-full-knowledge, panel (b), k=9
      TPR                      EVAL_180K.csv      seeded_tpr_defender
      FPR (attacker)           EVAL_180K.csv      clean_fpr_attacker
      FPR (defender)           EVAL_180K.csv      clean_fpr_defender

Every FPR is measured on the 180,000 unmarked conversations (clean_fpr_*), at the
paper's operating point: a per-marker false-positive rate of 0.5% (threshold 0.005).

Tier (a): reads only the CSVs in results/; no GPU.

    python code/figures/plot_paper_panels.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES, OUT = REPO / "results", REPO / "results" / "figures"
THRESHOLD = 0.005
BLUE, ORANGE = "steelblue", "tomato"


def col(fn, k, c):
    rows = [r for r in csv.DictReader(open(RES / fn))
            if abs(float(r["threshold"]) - THRESHOLD) < 1e-12 and int(r["k"]) == k]
    if not rows:
        raise SystemExit(f"{fn}: no rows at threshold={THRESHOLD}, k={k}")
    rows.sort(key=lambda r: int(r["m"]))
    return [int(r["m"]) for r in rows], [float(r[c]) for r in rows]


def panel(k, series, figsize, ncol, anchor, out):
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"axes.edgecolor": "0.8", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=figsize)
    for label, fn, c, color, ls, mk, lw, ms in series:
        ms_, ys = col(fn, k, c)
        ax.plot(ms_, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=ms)
    ax.set_xticks(range(1, k + 1))
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("m (minimum matching semantics)", fontsize=10)
    ax.set_ylabel("Rate", fontsize=10)
    ax.tick_params(labelsize=9)
    for s in ax.spines.values():
        s.set_visible(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, anchor), ncol=ncol, fontsize=8, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{out}.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel(5, [("TPR (no attack)", "EVAL_180K.csv", "seeded_tpr_defender", BLUE, "-", "o", 1.7, 4.5),
              ("TPR (no knowledge)", "EVAL_REPHRASE.csv", "seeded_tpr_defender", BLUE, ":", "o", 1.7, 4.5),
              ("TPR (partial knowledge)", "EVAL_MAPPING.csv", "evasion_tpr_K", BLUE, "--", "^", 1.7, 4.5),
              ("FPR (no attack)", "EVAL_180K.csv", "clean_fpr_defender", ORANGE, "-", "s", 1.7, 4.5)],
          figsize=(4.45, 1.72), ncol=2, anchor=-0.31, out="communications_rephrase")
    panel(9, [("TPR", "EVAL_180K.csv", "seeded_tpr_defender", BLUE, "-", "o", 1.5, 4),
              ("FPR (attacker)", "EVAL_180K.csv", "clean_fpr_attacker", ORANGE, ":", "s", 1.5, 4),
              ("FPR (defender)", "EVAL_180K.csv", "clean_fpr_defender", ORANGE, "-", "s", 1.5, 4)],
          figsize=(4.3, 1.95), ncol=3, anchor=-0.27, out="tpr_fpr_before_k9")


if __name__ == "__main__":
    main()
