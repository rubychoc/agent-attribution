#!/usr/bin/env python3
"""
Per-class FPR-constrained threshold sweep.

This module owns only the sweep math (_fpr_sweep_single, threshold_sweep_fpr).
All data definitions, loading, and splitting live in train_modernbert.py.

As a CLI script it:
  1. Reproduces the exact validation split from training (via train_modernbert).
  2. Runs inference with the saved best model.
  3. Computes thresholds for --target_fpr.
  4. Merges the result into threshold_sweep.json without overwriting other FPR entries.

Usage:
    python threshold_sweep.py --target_fpr 0.01
    python threshold_sweep.py --target_fpr 0.005   # adds without overwriting 0.01
"""

import argparse
import json
from pathlib import Path

# Base paths (anonymous — resolved relative to this script)
_SCRIPT_DIR = Path(__file__).resolve().parent          # web_agents/semantic_canaries/
_BASE_DIR   = _SCRIPT_DIR.parent.parent                # repo root (agent-attribution/)
_DATA_DIR   = _BASE_DIR / "web_agents" / "datasets"

_DEFAULT_DATA_PATH  = str(_DATA_DIR / "modernBERT_training_data" / "formatted_bert_data.json")
_DEFAULT_MODEL_PATH = str(_BASE_DIR / "models" / "modernBERT_semantic_detector" / "best_model.pt")
_DEFAULT_OUTPUT     = str(_SCRIPT_DIR / "threshold_sweep.json")
import os

import numpy as np
import torch


def _fpr_sweep_single(scores_1d: np.ndarray, labels_1d: np.ndarray, fpr_targets: list[float]) -> dict:
    """FPR threshold sweep for a single label's active predictions."""
    N_neg = int((labels_1d == 0).sum())
    N_pos = int((labels_1d == 1).sum())

    if N_neg == 0:
        neg_scores_sorted = np.array([])
    else:
        neg_scores_sorted = np.sort(scores_1d[labels_1d == 0])[::-1]

    result = {}
    for fpr_target in fpr_targets:
        max_fp = int(np.floor(N_neg * fpr_target))

        if N_neg == 0:
            threshold = 0.0
        elif max_fp == 0:
            threshold = float(neg_scores_sorted[0]) + 1e-6
        elif max_fp >= N_neg:
            threshold = 0.0
        else:
            threshold = float(neg_scores_sorted[max_fp]) + 1e-6

        threshold = min(threshold, 1.0)

        preds = (scores_1d >= threshold).astype(float)
        tp = float(((preds == 1) & (labels_1d == 1)).sum())
        fp = float(((preds == 1) & (labels_1d == 0)).sum())
        fn = float(((preds == 0) & (labels_1d == 1)).sum())

        actual_fpr = fp / (N_neg + 1e-8)
        tpr        = tp / (N_pos + 1e-8)
        precision  = tp / (tp + fp + 1e-8)
        f1         = 2 * precision * tpr / (precision + tpr + 1e-8)

        result[fpr_target] = {
            "threshold": threshold,
            "fpr":       actual_fpr,
            "tpr":       tpr,
            "precision": precision,
            "f1":        f1,
        }
    return result


def threshold_sweep_fpr(
    all_logits: torch.Tensor,
    all_labels: torch.Tensor,
    all_masks: torch.Tensor,
    semantics: list[str],
    fpr_targets: list[float] = (0.0, 0.005, 0.01),
) -> dict:
    """
    Per-semantic threshold sweep.

    Returns: {semantic_name: {fpr_target: {threshold, fpr, tpr, precision, f1}}}
    """
    scores = torch.sigmoid(all_logits).numpy()  # (N, C)
    labels = all_labels.numpy()                  # (N, C)
    masks  = all_masks.numpy().astype(bool)      # (N, C)

    results = {}
    for i, sem in enumerate(semantics):
        active_i = masks[:, i]
        if active_i.sum() == 0:
            results[sem] = {}
            continue
        scores_i = scores[active_i, i]
        labels_i = labels[active_i, i]
        results[sem] = _fpr_sweep_single(scores_i, labels_i, list(fpr_targets))
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Threshold sweep on the training validation split"
    )
    parser.add_argument(
        "--data_path",
        default=_DEFAULT_DATA_PATH,
    )
    parser.add_argument(
        "--model_path", default=_DEFAULT_MODEL_PATH,
        help="Path to the saved best_model.pt checkpoint",
    )
    parser.add_argument(
        "--target_fpr", type=float, default=0.01,
        help="FPR target for threshold selection",
    )
    parser.add_argument(
        "--output",
        default=_DEFAULT_OUTPUT,
        help="Path to threshold_sweep.json; new FPR entry is merged without overwriting others",
    )
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Deferred import: train_modernbert owns SEMANTICS, data loading, and the split.
    from train_modernbert import (  # noqa: PLC0415
        SEMANTICS, MODEL_NAME,
        SemanticHTMLDataset, ModernBERTMultiHead,
        MaskedBCEWithLogitsLoss, evaluate, get_val_records,
    )
    from transformers import AutoTokenizer  # noqa: PLC0415
    from torch.utils.data import DataLoader  # noqa: PLC0415

    # ---- device & precision ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(f"Device: {device} | AMP dtype: {amp_dtype}")

    # ---- reproduce training val split ----
    print(f"Loading data from {args.data_path} ...")
    val_records = get_val_records(args.data_path, args.seed)
    print(f"  Val split: {len(val_records)} records (seed={args.seed})")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    val_set = SemanticHTMLDataset(val_records, tokenizer, max_length=args.max_length)
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # ---- load best model ----
    print(f"Loading model from {args.model_path} ...")
    model = ModernBERTMultiHead().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device), strict=False)

    # ---- inference ----
    loss_fn = MaskedBCEWithLogitsLoss()
    _, all_logits, all_labels, all_masks = evaluate(
        model, val_loader, loss_fn, device, amp_dtype, desc="Val sweep"
    )

    # ---- sweep ----
    sweep = threshold_sweep_fpr(all_logits, all_labels, all_masks, SEMANTICS, [args.target_fpr])

    # ---- print summary ----
    header = (
        f"{'Class':<35} {'Threshold':>10} {'FPR':>8} {'TPR':>8}"
        f" {'Precision':>10} {'F1':>8}"
    )
    print(f"\n{header}")
    print("-" * len(header))
    for sem in SEMANTICS:
        m = sweep.get(sem, {}).get(args.target_fpr)
        if m is None:
            print(f"  {sem:<33}  (skipped)")
            continue
        print(
            f"  {sem:<33}  {m['threshold']:>10.6f}  {m['fpr']:>8.4f}  "
            f"{m['tpr']:>8.4f}  {m['precision']:>10.4f}  {m['f1']:>8.4f}"
        )

    # ---- merge into existing JSON ----
    existing: dict = {}
    if os.path.isfile(args.output):
        with open(args.output, encoding="utf-8") as f:
            existing = json.load(f)

    for sem, fpr_results in sweep.items():
        if sem not in existing:
            existing[sem] = {}
        for fpr_t, m in fpr_results.items():
            existing[sem][str(fpr_t)] = m

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)

    print(f"\nFPR={args.target_fpr} thresholds merged into {args.output}")


if __name__ == "__main__":
    main()
