#!/usr/bin/env python3
"""Four-curve attribution figures: defender vs full-knowledge attacker.

Follows the existing paper panels (`tpr_fpr_k*.pdf`) so the new figure drops in
beside them: x is m, y is attribution rate, one panel per k.

Encoding is redundant so nothing depends on color alone:

    party   defender = blue + circles,  attacker = vermillion + squares
    metric  TPR = solid,                FPR = dotted

Blue against vermillion is the standard colorblind-safe pair, and marker shape
plus line style each separate the four series on their own.

    python plot_curves.py --results results/verified/clean \
        --out ../eval/figures/verified-clean
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFENDER = "#1f6fb4"
ATTACKER = "#d55e00"

SERIES = [
    ("tpr_defender", "TPR (defender)", DEFENDER, "-", "o", "full"),
    ("fpr_defender", "FPR (defender)", DEFENDER, ":", "o", "none"),
    ("tpr_attacker", "TPR (attacker)", ATTACKER, "-", "s", "full"),
    ("fpr_attacker", "FPR (attacker)", ATTACKER, ":", "s", "none"),
]


def draw(ax, result: dict, title: str) -> None:
    by_m = {int(m): row for m, row in result["by_m"].items()}
    ms = sorted(by_m)
    for key, label, color, style, marker, fill in SERIES:
        ax.plot(
            ms, [by_m[m][key] for m in ms],
            label=label, color=color, linestyle=style, marker=marker,
            fillstyle=fill, markersize=6, linewidth=2,
            markeredgewidth=1.6, markerfacecolor="white" if fill == "none" else color,
        )
    ax.set_title(title)
    ax.set_xlabel("m (minimum matching semantics)")
    ax.set_ylabel("Attribution Rate")
    ax.set_xticks(ms)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)


def draw_roc(ax, result: dict, title: str) -> None:
    """Same data as an ROC, sweeping m. Makes the asymmetry easier to read:
    the defender hugs the top-left corner, the attacker sits near the diagonal."""
    by_m = {int(m): row for m, row in result["by_m"].items()}
    ms = sorted(by_m)
    for party, label, color, marker in [
        ("defender", "defender", DEFENDER, "o"),
        ("attacker", "attacker", ATTACKER, "s"),
    ]:
        fpr = [by_m[m][f"fpr_{party}"] for m in ms]
        tpr = [by_m[m][f"tpr_{party}"] for m in ms]
        ax.plot(fpr, tpr, color=color, marker=marker, markersize=6, linewidth=2,
                label=label)
        for m in (ms[0], ms[len(ms) // 2], ms[-1]):
            ax.annotate(f"m={m}", (by_m[m][f"fpr_{party}"], by_m[m][f"tpr_{party}"]),
                        textcoords="offset points", xytext=(5, -11), fontsize=8,
                        color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, type=Path,
                    help="directory of k*.json files from compute_tpr_fpr.py")
    ap.add_argument("--out", required=True, type=Path, help="output prefix")
    ap.add_argument("--headline-k", type=int, default=7)
    args = ap.parse_args()

    files = sorted(args.results.glob("k*.json"), key=lambda p: int(p.stem[1:]))
    if not files:
        raise SystemExit(f"no k*.json under {args.results}")
    results = {int(p.stem[1:]): json.loads(p.read_text()) for p in files}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Headline panel.
    if args.headline_k in results:
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        draw(ax, results[args.headline_k], f"k={args.headline_k}")
        ax.legend(fontsize=9, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(f"{args.out}_k{args.headline_k}.pdf", bbox_inches="tight")
        fig.savefig(f"{args.out}_k{args.headline_k}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.out}_k{args.headline_k}.pdf")

        fig, ax = plt.subplots(figsize=(4.4, 3.9))
        draw_roc(ax, results[args.headline_k], f"k={args.headline_k}")
        ax.legend(fontsize=9, framealpha=0.9, loc="lower right")
        fig.tight_layout()
        fig.savefig(f"{args.out}_roc_k{args.headline_k}.pdf", bbox_inches="tight")
        fig.savefig(f"{args.out}_roc_k{args.headline_k}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {args.out}_roc_k{args.headline_k}.pdf")

    # All-k panel rows for the appendix: rates vs m on top, ROC underneath.
    ks = sorted(results)
    fig, axes = plt.subplots(2, len(ks), figsize=(4.2 * len(ks), 7.6), squeeze=False)
    for ax, k in zip(axes[0], ks):
        draw(ax, results[k], f"k={k}  (n={results[k]['n_pos']})")
    for ax, k in zip(axes[1], ks):
        draw_roc(ax, results[k], f"k={k}")
    axes[0][0].legend(fontsize=9, framealpha=0.9)
    axes[1][0].legend(fontsize=9, framealpha=0.9, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{args.out}_all_k.pdf", bbox_inches="tight")
    fig.savefig(f"{args.out}_all_k.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}_all_k.pdf")


if __name__ == "__main__":
    main()
