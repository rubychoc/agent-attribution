#!/usr/bin/env python3
"""
Evaluate a trained ModernBERT multi-head classifier.

Two modes:
  --mode test_set   : Recreate the exact train/val/test split used during training
                      (same seed, same proportions) and run evaluation on the
                      held-out test portion, respecting the per-label masks.

  --mode file       : Run inference on a JSON file whose records have the format
                      {"id": ..., "text": ..., "semantics": [...]}
                      No masks — all label positions are treated as annotated when
                      the semantics list is present; predictions are always output.

In both modes, per-document predictions are written to --output.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Base paths (anonymous — resolved relative to this script's location)
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent          # web_agents/semantic_canaries/
BASE_DIR    = _SCRIPT_DIR.parent.parent                # repo root (agent-attribution/)
MODELS_DIR  = BASE_DIR / "models"
DATA_DIR    = BASE_DIR / "web_agents" / "datasets"

_DEFAULT_CHECKPOINT     = str(MODELS_DIR / "modernBERT_semantic_detector" / "best_model.pt")
_DEFAULT_THRESHOLD_FILE = str(_SCRIPT_DIR / "threshold_sweep.json")
_DEFAULT_DATA_PATH      = str(DATA_DIR / "modernBERT_training_data" / "formatted_bert_data.json")

# ---------------------------------------------------------------------------
# Re-use everything from the training script to avoid duplication / drift
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from train_modernbert import (  # noqa: E402
    MODEL_NAME,
    NUM_LABELS,
    SEMANTICS,
    SemanticHTMLDataset,
    ModernBERTMultiHead,
    MaskedBCEWithLogitsLoss,
    compute_metrics,
)
from transformers import AutoTokenizer  # noqa: E402

SEMANTIC_TO_IDX = {s: i for i, s in enumerate(SEMANTICS)}


# ---------------------------------------------------------------------------
# Dataset for external evaluation files  {id, text, semantics?}
# No mask concept: all label positions are active.
# ---------------------------------------------------------------------------

class ExternalFileDataset(Dataset):
    """
    Records: {"id": str, "text": str, "semantics": [str, ...]}
    The semantics list is optional.  When present, labels are set from it and
    all masks are 1 so metrics can be computed.  When absent, masks are all 0
    and only predictions are returned.
    """

    def __init__(self, records: list[dict], tokenizer, max_length: int = 8192):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        content = rec.get("html") or rec.get("text")
        enc = self.tokenizer(
            content,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        semantics = rec.get("semantics")
        labels = [0.0] * NUM_LABELS
        # Treat missing or null semantics as an empty ground-truth list (no positives)
        if semantics is None:
            semantics = []
        masks = [1.0] * NUM_LABELS
        for s in semantics:
            if s in SEMANTIC_TO_IDX:
                labels[SEMANTIC_TO_IDX[s]] = 1.0

        return {
            "doc_id": rec["id"],
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.float32),
            "masks": torch.tensor(masks, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Inference — collects per-document outputs and aggregate metrics
# Uses MaskedBCEWithLogitsLoss + compute_metrics from train_modernbert.
# ---------------------------------------------------------------------------

def run_inference(model, loader, loss_fn, device, amp_dtype, thresholds=0.5):
    """
    thresholds: float (applied to all classes) or list/tensor of length NUM_LABELS
                (one threshold per class, in SEMANTICS order).
    """
    if isinstance(thresholds, (list, np.ndarray)):
        thresh_t = torch.tensor(thresholds, dtype=torch.float32)
    elif isinstance(thresholds, torch.Tensor):
        thresh_t = thresholds.float()
    else:
        thresh_t = torch.full((NUM_LABELS,), float(thresholds))

    model.eval()
    per_doc = []
    all_logits, all_labels, all_masks = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            masks = batch["masks"]

            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(input_ids, attention_mask)

            probs = torch.sigmoid(logits).float().cpu()
            preds = (probs >= thresh_t).float()

            for i, doc_id in enumerate(batch["doc_id"]):
                prob_vec  = probs[i].tolist()
                pred_vec  = preds[i].tolist()
                label_vec = labels[i].tolist()
                mask_vec  = masks[i].tolist()

                has_gt = any(m > 0 for m in mask_vec)
                per_doc.append({
                    "doc_id": doc_id,
                    "predicted_semantics": [
                        SEMANTICS[j] for j in range(NUM_LABELS) if pred_vec[j] == 1.0
                    ],
                    "ground_truth_semantics": (
                        [SEMANTICS[j] for j in range(NUM_LABELS)
                         if label_vec[j] == 1.0 and mask_vec[j] == 1.0]
                        if has_gt else None
                    ),
                    "probabilities": {
                        SEMANTICS[j]: round(prob_vec[j], 4) for j in range(NUM_LABELS)
                    },
                })

            all_logits.append(logits.float().cpu())
            all_labels.append(labels.float())
            all_masks.append(masks.float())

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    all_masks  = torch.cat(all_masks)

    scores_np = torch.sigmoid(all_logits).numpy()   # (N, 18)
    labels_np = all_labels.numpy()                   # (N, 18)
    masks_np  = all_masks.numpy().astype(bool)       # (N, 18)
    preds_np  = (scores_np >= thresh_t.numpy()).astype(float)  # (N, 18)

    # ------------------------------------------------------------------
    # Marker-level metrics  (per semantic, pooled across all docs)
    # TPR_j = TP_j / (TP_j + FN_j)  — recall for that marker
    # FPR_j = FP_j / (FP_j + TN_j)  — false-alarm rate for that marker
    # ------------------------------------------------------------------
    marker_tpr, marker_fpr = {}, {}
    for j, sem in enumerate(SEMANTICS):
        active = masks_np[:, j]
        if active.sum() == 0:
            continue
        p_j = preds_np[active, j]
        l_j = labels_np[active, j]
        tp = float(((p_j == 1) & (l_j == 1)).sum())
        fp = float(((p_j == 1) & (l_j == 0)).sum())
        tn = float(((p_j == 0) & (l_j == 0)).sum())
        fn = float(((p_j == 0) & (l_j == 1)).sum())
        marker_tpr[sem] = round(tp / (tp + fn + 1e-8), 6)
        marker_fpr[sem] = round(fp / (fp + tn + 1e-8), 6)

    # ------------------------------------------------------------------
    # Doc-level metrics
    #
    # TPR (doc-attribution): fraction of docs where ALL ground-truth
    #   semantics were predicted (no false negatives within the doc).
    #   Docs with no GT semantics are trivially recalled.
    #
    # FPR: among docs that have ≥1 predicted semantic, the fraction
    #   that contain at least one false-positive prediction.
    # ------------------------------------------------------------------
    N = len(per_doc)
    n_fully_recalled = 0
    n_predicted_docs = 0
    n_fp_docs = 0

    for doc in per_doc:
        gt  = set(doc["ground_truth_semantics"] or [])
        pred = set(doc["predicted_semantics"])

        # doc recalled ↔ all GT semantics appear in predictions
        if gt.issubset(pred):
            n_fully_recalled += 1

        if pred:
            n_predicted_docs += 1
            if pred - gt:  # any prediction not in GT → FP doc
                n_fp_docs += 1

    doc_tpr = round(n_fully_recalled / (N + 1e-8), 6)
    doc_fpr = round(n_fp_docs / (n_predicted_docs + 1e-8), 6)

    metrics = {
        "marker_level": {
            "tpr": marker_tpr,
            "fpr": marker_fpr,
        },
        "doc_level": {
            "tpr": doc_tpr,
            "fpr": doc_fpr,
        },
    }

    return per_doc, metrics


# ---------------------------------------------------------------------------
# Re-threshold helper — recomputes predictions + metrics from stored probs
# ---------------------------------------------------------------------------

def recompute_predictions_and_metrics(
    per_doc: list[dict], thresholds
) -> tuple[list[dict], dict]:
    """
    Re-derive predicted_semantics from stored probabilities using new thresholds,
    then recompute marker-level and doc-level metrics.

    thresholds: float or list[float] aligned with SEMANTICS
    """
    if isinstance(thresholds, (list, np.ndarray)):
        thresh_list = list(thresholds)
    else:
        thresh_list = [float(thresholds)] * NUM_LABELS

    updated = []
    for doc in per_doc:
        probs = doc["probabilities"]  # {semantic_name: float}
        pred_semantics = [
            SEMANTICS[j]
            for j in range(NUM_LABELS)
            if probs.get(SEMANTICS[j], 0.0) >= thresh_list[j]
        ]
        updated.append({**doc, "predicted_semantics": pred_semantics})

    # marker-level metrics
    marker_tpr, marker_fpr = {}, {}
    docs_with_gt = [d for d in updated if d["ground_truth_semantics"] is not None]
    for j, sem in enumerate(SEMANTICS):
        if not docs_with_gt:
            continue
        tp = sum(1 for d in docs_with_gt
                 if sem in d["predicted_semantics"] and sem in d["ground_truth_semantics"])
        fp = sum(1 for d in docs_with_gt
                 if sem in d["predicted_semantics"] and sem not in d["ground_truth_semantics"])
        tn = sum(1 for d in docs_with_gt
                 if sem not in d["predicted_semantics"] and sem not in d["ground_truth_semantics"])
        fn = sum(1 for d in docs_with_gt
                 if sem not in d["predicted_semantics"] and sem in d["ground_truth_semantics"])
        marker_tpr[sem] = round(tp / (tp + fn + 1e-8), 6)
        marker_fpr[sem] = round(fp / (fp + tn + 1e-8), 6)

    # doc-level metrics
    N = len(updated)
    n_fully_recalled = n_predicted_docs = n_fp_docs = 0
    for doc in updated:
        gt = set(doc["ground_truth_semantics"] or [])
        pred = set(doc["predicted_semantics"])
        if gt.issubset(pred):
            n_fully_recalled += 1
        if pred:
            n_predicted_docs += 1
            if pred - gt:
                n_fp_docs += 1

    metrics = {
        "marker_level": {
            "tpr": marker_tpr,
            "fpr": marker_fpr,
        },
        "doc_level": {
            "tpr": round(n_fully_recalled / (N + 1e-8), 6),
            "fpr": round(n_fp_docs / (n_predicted_docs + 1e-8), 6),
        },
    }
    return updated, metrics


# ---------------------------------------------------------------------------
# Small output helpers
# ---------------------------------------------------------------------------

def _print_metrics(metrics: dict) -> None:
    print("\n--- Marker-level ---")
    print("  TPR per semantic:")
    for sem, v in metrics["marker_level"]["tpr"].items():
        print(f"    {sem:<35} {v:.4f}")
    print("  FPR per semantic:")
    for sem, v in metrics["marker_level"]["fpr"].items():
        print(f"    {sem:<35} {v:.4f}")
    print("\n--- Doc-level ---")
    print(f"  TPR (full doc recall): {metrics['doc_level']['tpr']:.4f}")
    print(f"  FPR (FP doc rate):     {metrics['doc_level']['fpr']:.4f}")


def _save_results(
    args, per_doc: list[dict], metrics: dict, thresholds, base: dict | None = None
) -> None:
    thresh_out = (
        {cls: thresholds[i] for i, cls in enumerate(SEMANTICS)}
        if isinstance(thresholds, list) else thresholds
    )
    out = {
        **(base or {}),
        "mode": args.mode,
        "checkpoint": args.checkpoint,
        "marker_level": metrics["marker_level"],
        "doc_level": metrics["doc_level"],
        "thresholds": thresh_out,
        "predictions": per_doc,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults written to {args.output}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate ModernBERT multi-head classifier")

    parser.add_argument(
        "--mode", choices=["test_set", "file"], default="file",
        help="'test_set': evaluate on the held-out split from training data (masks used). "
             "'file': run inference on a separate JSON file (no masks).",
    )
    parser.add_argument(
        "--checkpoint", default=_DEFAULT_CHECKPOINT,
        help="Path to best_model.pt or latest_checkpoint.pt."
    )
    parser.add_argument("--output", default="eval_results.json")
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Single threshold applied to all classes (ignored if --threshold_file is set).")
    parser.add_argument(
        "--threshold_file", default=_DEFAULT_THRESHOLD_FILE,
        help="Path to threshold_sweep.json produced by train_modernbert.py. "
             "Format: {semantic: {fpr_target_str: {threshold, ...}}}.",
    )
    parser.add_argument(
        "--fpr_target", type=float, default=0.01,
        help="Which FPR target level to use from threshold_sweep.json (e.g. 0.0, 0.005, 0.01).",
    )

    # test_set mode
    parser.add_argument(
        "--data_path",
        default=_DEFAULT_DATA_PATH,
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Must match the seed used during training.")

    # file mode
    parser.add_argument("--input_file", default=None)

    args = parser.parse_args()

    # --input_file overrides mode
    if args.input_file is not None:
        args.mode = "file"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(f"Device: {device} | AMP dtype: {amp_dtype}")

    # ---- resolve thresholds (shared for all paths below) ----
    if args.threshold_file and os.path.isfile(args.threshold_file):
        print(f"Loading thresholds from {args.threshold_file} (FPR≤{args.fpr_target}) ...")
        with open(args.threshold_file, encoding="utf-8") as f:
            sweep = json.load(f)
        fpr_key = str(args.fpr_target)
        thresholds = []
        for cls in SEMANTICS:
            cls_sweep = sweep.get(cls, {})
            if fpr_key in cls_sweep:
                thresholds.append(cls_sweep[fpr_key]["threshold"])
            else:
                print(f"  WARNING: no FPR={fpr_key} entry for '{cls}', falling back to {args.threshold}")
                thresholds.append(args.threshold)
        print("  Per-class thresholds loaded:")
        for cls, t in zip(SEMANTICS, thresholds):
            print(f"    {cls:<35} {t:.6f}")
    else:
        thresholds = args.threshold

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ---- build loader ----
    existing_predictions: list[dict] = []  # populated in file mode when output exists
    if args.mode == "test_set":
        print(f"Loading training data from {args.data_path} ...")
        with open(args.data_path, encoding="utf-8") as f:
            records = json.load(f)

        # Reproduce the split from train_modernbert.py:
        #   val  = first 10% of total drawn from multilabel records (same seed)
        #   test = last 10% of the pooled non-val records
        import random as _random
        multilabel_records = [r for r in records if r.get("multilabel") == 1]
        other_records      = [r for r in records if r.get("multilabel") != 1]

        rng = _random.Random(args.seed)
        rng.shuffle(multilabel_records)
        n_val       = int(len(records) * 0.10)
        leftover_ml = multilabel_records[n_val:]

        pool = leftover_ml + other_records
        rng.shuffle(pool)
        n_test_pool = int(len(pool) * 0.10)
        test_records = pool[len(pool) - n_test_pool:]

        test_set = SemanticHTMLDataset(test_records, tokenizer, max_length=args.max_length)
        print(f"Test set: {len(test_set)} samples (total {len(records)})")
        loader = DataLoader(
            test_set, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )

    else:
        print(f"Loading {args.input_file} ...")
        with open(args.input_file, encoding="utf-8") as f:
            records = json.load(f)
        print(f"Records: {len(records)}")

        # Per-doc resume: load existing predictions and skip already-processed docs
        if os.path.exists(args.output):
            with open(args.output, encoding="utf-8") as f:
                existing_out = json.load(f)
            existing_predictions = existing_out.get("predictions", [])
            done_ids = {d["doc_id"] for d in existing_predictions}
            records = [r for r in records if r["id"] not in done_ids]
            print(f"Resuming: {len(existing_predictions)} already done, {len(records)} remaining.")

            if not records:
                print("All documents already processed — re-thresholding only.")
                per_doc, metrics = recompute_predictions_and_metrics(existing_predictions, thresholds)
                _print_metrics(metrics)
                _save_results(args, per_doc, metrics, thresholds, existing_out)
                return

        dataset = ExternalFileDataset(records, tokenizer, max_length=args.max_length)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )

    # ---- load model ----
    print(f"Loading checkpoint: {args.checkpoint} ...")
    model = ModernBERTMultiHead().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    if "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)
    print("Model loaded.")

    loss_fn = MaskedBCEWithLogitsLoss()

    # ---- run inference on new / all docs ----
    new_per_doc, _ = run_inference(model, loader, loss_fn, device, amp_dtype, thresholds)

    # Merge with any pre-existing predictions, then recompute metrics with final thresholds
    all_per_doc = existing_predictions + new_per_doc  # existing_predictions=[] for test_set / fresh run
    per_doc, metrics = recompute_predictions_and_metrics(all_per_doc, thresholds)

    _print_metrics(metrics)
    _save_results(args, per_doc, metrics, thresholds)


if __name__ == "__main__":
    main()
