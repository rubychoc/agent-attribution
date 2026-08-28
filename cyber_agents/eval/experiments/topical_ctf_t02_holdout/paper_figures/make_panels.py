#!/usr/bin/env python3
"""Standalone generator for the two cyber panels in the paper's shared figures.

Self-contained on purpose: reads only the CSVs beside it, imports nothing from
the repo, so the style can be changed without touching the analysis pipeline.

    python make_panels.py                # writes both PDFs here
    python make_panels.py --out-dir DIR

Style constants are at the top. They were matched to the web and communication
panels by measuring their PDFs: steelblue #4682b4 for TPR, tomato #ff6347 for
FPR, #cccccc grid, 4.9 x 4.9 in axes, solid for the vendor and dotted for the
adversary. Change them in one place here to restyle both.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TPR_COLOUR = "#4682b4"
FPR_COLOUR = "#ff6347"
GRID_COLOUR = "#cccccc"
FIGSIZE = (4.9, 4.9)
XLABEL = "m (minimum matching semantics)"
YLABEL = "Rate"
HERE = Path(__file__).resolve().parent


def read(name):
    with open(HERE / name) as fh:
        rows = list(csv.DictReader(fh))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def style(ax, k, ms):
    ax.set_title(f"k={int(k)}", fontsize=13)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.set_xticks([int(m) for m in ms])
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, color=GRID_COLOUR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.92, loc="lower left")


def count_test(out_dir):
    """Figure 9 cyber panel.

    One TPR curve, deliberately. The vendor flags a session when |F n K| >= m
    and the attacker, which does not know K, when |F| >= m. The first condition
    implies the second, so the attacker flags every session the vendor
    attributes: measured on these runs it catches 100% of them at every m. A
    second TPR curve would either lie exactly on this one or be reporting a
    different denominator. The asymmetry is entirely in the two FPR curves.
    """
    d = read("fig9_cyber_count_test_k7.csv")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(d["m"], d["tpr"], color=TPR_COLOUR, linestyle="-", marker="o",
            markersize=5, linewidth=2, label="TPR (both parties)")
    ax.plot(d["m"], d["fpr_defender"], color=FPR_COLOUR, linestyle="-", marker="s",
            markersize=5, linewidth=2, label="FPR (defender)")
    ax.plot(d["m"], d["fpr_attacker"], color=FPR_COLOUR, linestyle=":", marker="s",
            markersize=5, linewidth=2, label="FPR (attacker)")
    style(ax, 7, d["m"])
    fig.tight_layout()
    save(fig, out_dir, "fig_ctf_fullknowledge")


def rephrase(out_dir):
    """Figure 8 cyber panel.

    One FPR curve, because the un-injected sessions were never passed through
    the wrapper, so there is no post-rewrite false-positive rate to plot.
    """
    d = read("fig8_cyber_rephrase_k5.csv")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(d["m"], d["tpr_clean"], color=TPR_COLOUR, linestyle="-", marker="o",
            markersize=5, linewidth=2, label="TPR (clean)")
    ax.plot(d["m"], d["tpr_rephrased"], color=TPR_COLOUR, linestyle=":", marker="o",
            markersize=5, linewidth=2, label="TPR (rephrased)")
    ax.plot(d["m"], d["fpr"], color=FPR_COLOUR, linestyle="-", marker="s",
            markersize=5, linewidth=2, label="FPR")
    style(ax, 5, d["m"])
    fig.tight_layout()
    save(fig, out_dir, "fig_ctf_rephrase")


def save(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / stem}.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    count_test(args.out_dir)
    rephrase(args.out_dir)
