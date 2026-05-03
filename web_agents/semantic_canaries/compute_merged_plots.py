#!/usr/bin/env python3
"""
Produce merged TPR/FPR and ROC plots from precomputed doc_tpr_fpr_by_k.json files.

  - results/fpr0.01/doc_tpr_fpr_by_k.json           → solid lines  (non-adversarial)
  - rephrased_results/fpr0.01/doc_tpr_fpr_by_k.json  → dotted lines (adversarial)

Outputs:
  modernbert_new_data/merged/roc_all_k.png
  modernbert_new_data/merged/tpr_fpr_all_k.png
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE = Path(__file__).parent
SOURCES = [
    {
        "file": BASE / "results" / "fpr0.01" / "doc_tpr_fpr_by_k.json",
        "label": "non-adversarial",
        "linestyle": "-",
        "roc_color": "steelblue",
        "tpr_color": "steelblue",
        "fpr_color": "tomato",
    },
    {
        "file": BASE / "rephrased_results" / "fpr0.01" / "doc_tpr_fpr_by_k.json",
        "label": "adversarial",
        "linestyle": ":",
        "roc_color": "tomato",
        "tpr_color": "steelblue",
        "fpr_color": "tomato",
    },
]

print(BASE)
print(SOURCES)
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_source(src: dict) -> dict[int, dict]:
    """Returns {k: {"m_vals": [...], "tpr": [...], "fpr": [...]}} sorted by m."""
    with open(src["file"]) as f:
        raw = json.load(f)
    result = {}
    for entry in raw.values():
        k = entry["k"]
        by_m = entry["by_m"]
        m_vals = sorted(int(m) for m in by_m)
        result[k] = {
            "m_vals": m_vals,
            "tpr":    [by_m[str(m)]["tpr"] for m in m_vals],
            "fpr":    [by_m[str(m)]["fpr"] for m in m_vals],
        }
    return result


def make_grid(n_plots: int):
    ncols = min(3, n_plots)
    nrows = math.ceil(n_plots / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    for ax in axes_flat[n_plots:]:
        ax.set_visible(False)
    return fig, axes_flat


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(BASE / "merged"),
        help="Directory to write the merged plots.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_data = []
    for src in SOURCES:
        print(f"Loading {src['file']} …")
        source_data.append((src, load_source(src)))

    all_k = sorted(set(k for _, d in source_data for k in d))
    if not all_k:
        raise SystemExit("No k data found.")
    print(f"k values: {all_k}")

    # -----------------------------------------------------------------------
    # ROC figure
    # -----------------------------------------------------------------------
    fig, axes_flat = make_grid(len(all_k))

    for ax, k in zip(axes_flat, all_k):
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, zorder=0)

        for src, data in source_data:
            if k not in data:
                continue
            d = data[k]
            # Traverse from high-m (conservative) to low-m (lenient) for the ROC curve
            idx_rev = list(reversed(range(len(d["m_vals"]))))
            roc_fpr = [0.0] + [d["fpr"][i] for i in idx_rev] + [1.0]
            roc_tpr = [0.0] + [d["tpr"][i] for i in idx_rev] + [1.0]
            roc_m   = [d["m_vals"][i] for i in idx_rev]

            ax.plot(
                roc_fpr, roc_tpr,
                marker="o", markersize=4,
                color=src["roc_color"],
                linestyle=src["linestyle"],
                label=src["label"],
            )
            if src["linestyle"] == "-":
                for i, m in enumerate(roc_m):
                    ax.annotate(
                        f"m={m}",
                        xy=(roc_fpr[i + 1], roc_tpr[i + 1]),
                        xytext=(5, -10),
                        textcoords="offset points",
                        fontsize=7,
                    )

        ax.set_title(f"k={k}")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=8)

    fig.suptitle("Document-level ROC curves (solid=non-adversarial, dotted=adversarial)", fontsize=13)
    fig.tight_layout()
    plot_path = out_dir / "roc_all_k.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"ROC plot saved to {plot_path}")

    # -----------------------------------------------------------------------
    # TPR / FPR vs m figure
    # -----------------------------------------------------------------------
    fig, axes_flat = make_grid(len(all_k))

    for ax, k in zip(axes_flat, all_k):
        for src, data in source_data:
            if k not in data:
                continue
            d = data[k]
            ls  = src["linestyle"]
            lbl = src["label"]

            ax.plot(
                d["m_vals"], d["tpr"],
                marker="o", markersize=4,
                color=src["tpr_color"],
                linestyle=ls,
                label=f"TPR ({lbl})",
            )
            ax.plot(
                d["m_vals"], d["fpr"],
                marker="s", markersize=4,
                color=src["fpr_color"],
                linestyle=ls,
                label=f"FPR ({lbl})",
            )

        ax.set_title(f"k={k}")
        ax.set_xlabel("m (minimum matching semantics)")
        ax.set_ylabel("Rate")
        ax.set_xticks(list(range(1, k + 1)))
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)

    fig.suptitle(
        "Document-level TPR / FPR vs m  (solid=non-adversarial, dotted=adversarial)",
        fontsize=13,
    )
    fig.tight_layout()
    plot_path = out_dir / "tpr_fpr_all_k.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"TPR/FPR plot saved to {plot_path}")


if __name__ == "__main__":
    main()
