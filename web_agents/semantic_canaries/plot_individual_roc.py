#!/usr/bin/env python3
"""
Per-semantic ROC curves combining non-adversarial (solid) and adversarial/rephrased
(dotted) results on a single axes. Each semantic gets one color; the adversarial
variant uses the same color with a dotted line. A black average ROC line is added
for each source (solid / dotted).

Output: modernbert_pruned/merged/roc_individual_semantics.png
"""

import json
import random
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("seaborn-v0_8-whitegrid")
from pathlib import Path



# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Base directory resolved relative to this script (anonymous path)
BASE = Path(__file__).resolve().parent  # web_agents/semantic_canaries/

SOURCES = [
    {"dir": BASE / "results",           "label": "non-adversarial", "linestyle": "-"},
    {"dir": BASE / "rephrased_results", "label": "adversarial",     "linestyle": ":"},
]

# Negatives are shared (same model / thresholds)
NEG_FILE = BASE / "results" / "eval_results_negative.json"

OUTPUT_PLOT = BASE / "merged" / "roc_individual_semantics.png"




THRESHOLD_STEP = 0.001
SEED = 42


# ---------------------------------------------------------------------------
# ROC computation
# ---------------------------------------------------------------------------

def roc_curve(pos_scores: list[float], neg_scores: list[float]) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.arange(0.0, 1.0 + THRESHOLD_STEP, THRESHOLD_STEP)
    pos_arr = np.array(pos_scores)
    neg_arr = np.array(neg_scores)
    n_pos, n_neg = len(pos_arr), len(neg_arr)
    tprs = (pos_arr[:, None] >= thresholds).sum(axis=0) / n_pos
    fprs = (neg_arr[:, None] >= thresholds).sum(axis=0) / n_neg
    return fprs, tprs


def auc_score(fprs: np.ndarray, tprs: np.ndarray) -> float:
    order = np.argsort(fprs)
    return float(np.trapz(tprs[order], fprs[order]))


# ---------------------------------------------------------------------------
# Load one source directory
# ---------------------------------------------------------------------------

def load_source(src: dict, all_neg_preds: list[dict], rng: random.Random) -> list[dict]:
    individual_dir = src["dir"] / "individual_semantics"
    sem_files = sorted(individual_dir.glob("*.json"))
    print(f"\n[{src['label']}] {len(sem_files)} semantic files in {individual_dir}")

    results = []
    for sem_file in sem_files:
        sem_name = sem_file.stem
        with open(sem_file) as f:
            data = json.load(f)

        preds = data["predictions"]
        pos_ids = {p["doc_id"] for p in preds}
        pos_scores = [p["probabilities"][sem_name] for p in preds]

        available_neg = [p for p in all_neg_preds if p["doc_id"] not in pos_ids]
        neg_sample = rng.sample(available_neg, len(available_neg))
        neg_scores = [p["probabilities"][sem_name] for p in neg_sample]

        fprs, tprs = roc_curve(pos_scores, neg_scores)
        auc = auc_score(fprs, tprs)
        print(f"  {sem_name}: AUC={auc:.4f}  (n_pos={len(pos_scores)}, n_neg={len(neg_scores)})")

        results.append({"sem": sem_name, "fprs": fprs, "tprs": tprs, "auc": auc})

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = random.Random(SEED)

    print(f"Loading negatives from {NEG_FILE} …")
    with open(NEG_FILE) as f:
        all_neg_preds = json.load(f)["predictions"]
    print(f"  {len(all_neg_preds)} negatives loaded.")

    source_results = {src["label"]: load_source(src, all_neg_preds, rng) for src in SOURCES}

    # Collect all semantic names (union) and assign a stable color per semantic
    all_sems = sorted({r["sem"] for results in source_results.values() for r in results})
    cmap = plt.colormaps["tab20"].resampled(max(len(all_sems), 1))
    color_map = {sem: cmap(i) for i, sem in enumerate(all_sems)}

    # Common threshold grid for averaging
    thresholds = np.arange(0.0, 1.0 + THRESHOLD_STEP, THRESHOLD_STEP)

    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot([0, 1], [0, 1], linestyle="--", color="lightgray", linewidth=0.8, zorder=0)

    for src in SOURCES:
        label   = src["label"]
        ls      = src["linestyle"]
        results = source_results[label]

        # Per-semantic curves
        tpr_matrix = []
        fpr_grid   = thresholds  # use threshold index as common x-axis proxy

        for rd in results:
            color = color_map[rd["sem"]]
            ax.plot(
                rd["fprs"], rd["tprs"],
                color=color, linewidth=1.2, linestyle=ls, alpha=0.75,
                label=f"{rd['sem']}  ({label}, AUC={rd['auc']:.3f})" if ls == "-" else None,
            )
            tpr_matrix.append(rd["tprs"])

        # Average curve (interpolate each onto a common FPR grid)
        common_fpr = np.linspace(0, 1, 500)
        interp_tprs = []
        for rd in results:
            order = np.argsort(rd["fprs"])
            interp_tprs.append(np.interp(common_fpr, rd["fprs"][order], rd["tprs"][order]))
        mean_tpr = np.mean(interp_tprs, axis=0)
        mean_auc = auc_score(common_fpr, mean_tpr)

        ax.plot(
            common_fpr, mean_tpr,
            color="black", linewidth=2.5, linestyle=ls, zorder=5,
            label=f"average ({label}, AUC={mean_auc:.3f})",
        )

    ax.set_xlabel("FPR", fontsize=11)
    ax.set_ylabel("TPR", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(
        "Per-semantic ROC curves\n(k=1)",
        fontsize=12,
    )
    ax.legend(fontsize=6.5, loc="lower right", framealpha=0.9, ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
