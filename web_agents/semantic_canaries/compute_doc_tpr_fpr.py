#!/usr/bin/env python3
"""
Compute document-level TPR and FPR for varying m (1..k) for each k-file
under modernbert_pruned/results/fpr0.005/.

For m in 1..k:
  TPR(m): fraction of positive docs where |predicted ∩ ground_truth| >= m
  FPR(m): fraction of negative docs where |predicted_semantics| >= m
           (negative docs filtered to exclude doc_ids present in the positive file)

Negative doc predictions are taken from eval_results_negative.json (same model,
same thresholds — verified to match).  Exactly len(pos_predictions) negatives
are sampled at random (without overlap) for each k.

Output: JSON file with one entry per k-file.
One TPR/FPR plot per k is saved alongside the JSON output.
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RESULTS_DIR = Path(__file__).parent / "results"
FPR_DIR = RESULTS_DIR / "fpr0.01"
NEG_PREDICTIONS_FILE =  RESULTS_DIR / "eval_results_negative.json"

K_VALUES = [1, 3, 5, 7, 9, 11, 13]


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------

def compute_tpr_fpr(pos_predictions: list[dict], neg_predictions: list[dict],
                    k: int) -> dict[int, dict[str, float]]:
    """
    Returns {m: {"tpr": float, "fpr": float, "n_pos": int, "n_neg": int}}
    for m in 1..k.
    """
    results = {}
    for m in range(1, k + 1):
        # TPR: TP if |predicted ∩ ground_truth| >= m
        tp = sum(
            1 for p in pos_predictions
            if len(set(p["predicted_semantics"]) & set(p["ground_truth_semantics"])) >= m
        )
        tpr = tp / len(pos_predictions) if pos_predictions else 0.0

        # FPR: FP if |predicted_semantics| >= m  (all predictions on negatives are wrong)
        fp = sum(1 for p in neg_predictions if len(p["predicted_semantics"]) >= m)
        fpr = fp / len(neg_predictions) if neg_predictions else 0.0

        results[m] = {
            "tpr": round(tpr, 6),
            "fpr": round(fpr, 6),
            "tp": tp,
            "fp": fp,
            "n_pos": len(pos_predictions),
            "n_neg": len(neg_predictions),
        }
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=str(FPR_DIR / "doc_tpr_fpr_by_k.json"),
        help="Output JSON file path.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for negative subsampling.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load negative predictions (all 8027 docs)
    print(f"Loading negative predictions from {NEG_PREDICTIONS_FILE} …")
    with open(NEG_PREDICTIONS_FILE) as f:
        neg_data = json.load(f)
    all_neg_preds: list[dict] = neg_data["predictions"]
    print(f"  {len(all_neg_preds)} negative documents loaded.")

    # Auto-discover k values from k*.json files in FPR_DIR
    k_files = sorted(FPR_DIR.glob("k*.json"), key=lambda p: int(p.stem[1:]))
    if not k_files:
        raise SystemExit(f"No k*.json files found in {FPR_DIR}")
    K_VALUES = [int(p.stem[1:]) for p in k_files]
    print(f"Discovered k values: {K_VALUES}")

    output: dict = {}
    roc_data: list[dict] = []  # collect per-k ROC data for combined plot

    for k in K_VALUES:
        k_file = FPR_DIR / f"k{k}.json"
        print(f"\nProcessing k={k}  ({k_file.name}) …")

        with open(k_file) as f:
            k_data = json.load(f)

        pos_predictions: list[dict] = k_data["predictions"]
        pos_ids = {p["doc_id"] for p in pos_predictions}
        print(f"  {len(pos_predictions)} positive documents.")

        # Filter negatives: exclude any doc_id that appears in the positive set
        available_neg = [p for p in all_neg_preds if p["doc_id"] not in pos_ids]
        print(f"  {len(available_neg)} negative documents available after overlap removal.")

        n_pos = len(pos_predictions)
        if len(available_neg) < n_pos:
            raise ValueError(
                f"k={k}: only {len(available_neg)} non-overlapping negatives available "
                f"but {n_pos} are needed."
            )
        neg_sample = rng.sample(available_neg, len(available_neg)) #n_pos)

        print(f"  Using {len(neg_sample)} negative documents for FPR computation.")

        m_results = compute_tpr_fpr(pos_predictions, neg_sample, k)

        output[f"k{k}"] = {
            "k": k,
            "n_pos": len(pos_predictions),
            "n_neg_used": len(neg_sample),
            "n_neg_available": len(available_neg),
            "by_m": m_results,
        }

        # Print summary table
        print(f"  {'m':>3}  {'TPR':>8}  {'FPR':>8}")
        print(f"  {'-'*3}  {'-'*8}  {'-'*8}")
        for m in range(1, k + 1):
            r = m_results[m]
            print(f"  {m:>3}  {r['tpr']:>8.4f}  {r['fpr']:>8.4f}")

        # --- Collect ROC data for combined plot ---
        m_vals_roc = list(range(k, 0, -1))
        tpr_vals_roc = [m_results[m]["tpr"] for m in m_vals_roc]
        fpr_vals_roc = [m_results[m]["fpr"] for m in m_vals_roc]
        # Also collect forward-order (m=1..k) for TPR/FPR vs m plot
        m_vals_fwd = list(range(1, k + 1))
        tpr_vals_fwd = [m_results[m]["tpr"] for m in m_vals_fwd]
        fpr_vals_fwd = [m_results[m]["fpr"] for m in m_vals_fwd]
        roc_data.append({
            "k": k,
            "m_vals_roc": m_vals_roc,
            "roc_fpr": [0.0] + fpr_vals_roc + [1.0],
            "roc_tpr": [0.0] + tpr_vals_roc + [1.0],
            "m_vals_fwd": m_vals_fwd,
            "tpr_vals_fwd": tpr_vals_fwd,
            "fpr_vals_fwd": fpr_vals_fwd,
        })

    # --- Helper to fill a dynamic grid ---
    def make_grid(n_plots):
        import math
        ncols = min(3, n_plots)
        nrows = math.ceil(n_plots / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows),
                                  squeeze=False)
        axes_flat = axes.flatten()
        for ax in axes_flat[n_plots:]:
            ax.set_visible(False)
        return fig, axes_flat

    # --- ROC combined figure ---
    fig, axes_flat = make_grid(len(roc_data))

    for ax, rd in zip(axes_flat, roc_data):
        k = rd["k"]
        roc_fpr = rd["roc_fpr"]
        roc_tpr = rd["roc_tpr"]
        m_vals_roc = rd["m_vals_roc"]

        ax.plot(roc_fpr, roc_tpr, marker="o", color="steelblue")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")

        for i, m in enumerate(m_vals_roc):
            ax.annotate(
                f"m={m}",
                xy=(roc_fpr[i + 1], roc_tpr[i + 1]),
                xytext=(5, -10),
                textcoords="offset points",
                fontsize=8,
            )

        ax.set_title(f"k={k}")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Document-level ROC curves", fontsize=14)
    fig.tight_layout()

    plot_path = out_path.parent / "roc_all_k.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nCombined ROC plot saved to {plot_path}")

    # --- TPR/FPR vs m combined figure ---
    fig, axes_flat = make_grid(len(roc_data))

    for ax, rd in zip(axes_flat, roc_data):
        k = rd["k"]
        m_vals = rd["m_vals_fwd"]
        tpr_vals = rd["tpr_vals_fwd"]
        fpr_vals = rd["fpr_vals_fwd"]

        ax.plot(m_vals, tpr_vals, marker="o", color="steelblue", label="TPR")
        ax.plot(m_vals, fpr_vals, marker="s", color="tomato", label="FPR")
        ax.set_title(f"k={k}")
        ax.set_xlabel("m (minimum matching semantics)")
        ax.set_ylabel("Rate")
        ax.set_xticks(m_vals)
        ax.set_ylim(-0.02, 1.02)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("Document-level TPR / FPR vs m", fontsize=14)
    fig.tight_layout()

    plot_path = out_path.parent / "tpr_fpr_all_k.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"TPR/FPR plot saved to {plot_path}")

    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
