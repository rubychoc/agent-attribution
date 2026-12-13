#!/usr/bin/env python3
"""
Standalone FPR-constrained threshold sweep for the MIL / chunked ModernBERT model.

The in-repo threshold_sweep.py is written for the OLD non-chunk model
(ModernBERTMultiHead + truncating SemanticHTMLDataset) and cannot be used on the
MIL checkpoint. This script mirrors the chunk trainer instead: it reproduces the
exact VALIDATION split, runs bag-of-chunks + per-label gated-attention inference,
and computes per-semantic thresholds — the same thing train_modernbert_chunks does
inside run_val_with_sweep, but as a one-off you can point at any chunk checkpoint.

Everything is imported from train_modernbert_chunks / threshold_sweep so nothing
drifts: same split (make_splits), same dataset/collate/model, same sweep math
(threshold_sweep_fpr), same FPR targets.

Output goes to a NEW file so it never clobbers a sweep a concurrently-training model
is writing: default appends '_current_eval' to the sweep basename.

Usage:
    python threshold_sweep_chunks.py                       # defaults: topical_chunks model, val split
    python threshold_sweep_chunks.py --model_path .../best_model.pt --output my_sweep_current_eval.json
"""

import argparse
import json
import os
from pathlib import Path

import paths

import torch
from torch.utils.data import DataLoader

_SCRIPT_DIR = Path(__file__).resolve().parent          # web_agents/semantic_canaries/
_BASE_DIR   = paths.REPO_ROOT

_DEFAULT_MODEL_PATH = str(paths.MODEL_DIR / "best_model.pt")
# Written to a NEW path on purpose: threshold_sweep_topical_chunks_verified.json is the
# sweep the trainer produced and the one the existing topical_results_verified/ numbers
# were computed with. Overwriting it would make those results unreproducible.
_DEFAULT_OUTPUT     = str(_SCRIPT_DIR / "threshold_sweep_topical_chunks_verified_full.json")

# All chunk machinery + the split come from the trainer (single source of truth).
from train_modernbert_chunks import (  # noqa: E402
    MODEL_NAME,
    SEMANTICS,
    ModernBERTMILMultiHead,
    ChunkedBagDataset,
    collate_bags,
    load_manifest,
    make_splits,
    evaluate,
    _DEFAULT_CHUNK_DIR as _TRAINER_CHUNK_DIR,
)

# The verified model was trained on chunked_verified/ (built from labeled_verified/),
# NOT the trainer's default chunked/. Calibrating on the wrong chunk dir would sweep a
# different label set than the model was fit to, and the split would not line up.
_DEFAULT_CHUNK_DIR = str(Path(_TRAINER_CHUNK_DIR).parent / "chunked_verified")
from training_common import MaskedBCEWithLogitsLoss, FPR_TARGETS  # noqa: E402
from training_common import threshold_sweep_fpr  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description="FPR threshold sweep for the MIL/chunked ModernBERT model (val split)"
    )
    parser.add_argument("--chunk_dir", default=_DEFAULT_CHUNK_DIR,
                        help="Directory with chunked/*.pt shards + manifest.json.")
    parser.add_argument("--model_path", default=_DEFAULT_MODEL_PATH,
                        help="Chunk model best_model.pt to sweep.")
    parser.add_argument("--output", default=_DEFAULT_OUTPUT,
                        help="Where to write the sweep JSON (kept separate from any "
                             "model currently training).")
    parser.add_argument("--split", choices=["val", "test", "train"], default="val",
                        help="Which split to calibrate thresholds on (val = as in training).")
    parser.add_argument("--fpr_targets", type=float, nargs="+",
                        default=[0.0, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
                        help="FPR targets to sweep. Default extends the trainer's "
                             "(0.0/0.005/0.01) with looser operating points, so "
                             "rethreshold_results.py --dst-fpr can reach them.")
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--max_chunks", type=int, default=8,
                        help="Max chunks kept per doc. Must match how the PROBABILITIES being "
                             "thresholded were produced: eval_modernbert_chunks.py runs with 8, "
                             "so a sweep at 4 would calibrate against a different doc view.")
    parser.add_argument("--docs_per_batch", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42,
                        help="Must match training so the split is reproduced.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    print(f"Device: {device} | AMP dtype: {amp_dtype}")

    # ---- reproduce the training split over the chunk manifest ----
    print(f"Loading chunk manifest from {args.chunk_dir} ...")
    manifest_rows = load_manifest(args.chunk_dir)
    train_rows, val_rows, test_rows = make_splits(manifest_rows, args.seed)
    rows = {"val": val_rows, "test": test_rows, "train": train_rows}[args.split]
    print(f"Split '{args.split}': {len(rows)} docs "
          f"(train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}, seed={args.seed})")

    from transformers import AutoTokenizer  # deferred so --help needs no download
    pad_id = AutoTokenizer.from_pretrained(MODEL_NAME).pad_token_id

    ds = ChunkedBagDataset([r["hash"] for r in rows], args.chunk_dir, args.max_length,
                           max_chunks=args.max_chunks)
    loader = DataLoader(
        ds, batch_size=args.docs_per_batch, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=lambda b: collate_bags(b, pad_id),
    )

    # ---- load chunk model ----
    print(f"Loading chunk model from {args.model_path} ...")
    model = ModernBERTMILMultiHead().to(device)
    state = torch.load(args.model_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=False)

    # ---- MIL inference over the split ----
    loss_fn = MaskedBCEWithLogitsLoss()
    _, all_logits, all_labels, all_masks = evaluate(
        model, loader, loss_fn, device, amp_dtype, desc=f"{args.split} sweep"
    )

    # ---- sweep (same math as the trainer) ----
    sweep = threshold_sweep_fpr(all_logits, all_labels, SEMANTICS, args.fpr_targets)

    # ---- print summary at the tightest FPR target ----
    tgt = min(args.fpr_targets)
    header = (f"{'Class':<35} {'Threshold':>10} {'FPR':>8} {'TPR':>8}"
              f" {'Precision':>10} {'F1':>8}")
    print(f"\n(FPR target {tgt})\n{header}\n" + "-" * len(header))
    for sem in SEMANTICS:
        m = sweep.get(sem, {}).get(tgt)
        if m is None:
            print(f"  {sem:<33}  (skipped)")
            continue
        print(f"  {sem:<33}  {m['threshold']:>10.6f}  {m['fpr']:>8.4f}  "
              f"{m['tpr']:>8.4f}  {m['precision']:>10.4f}  {m['f1']:>8.4f}")

    # ---- serialise (string FPR keys, same shape the eval expects) ----
    serialisable = {
        sem: {str(fpr_t): m for fpr_t, m in fpr_results.items()}
        for sem, fpr_results in sweep.items()
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2)
    print(f"\nSweep written to {args.output}")


if __name__ == "__main__":
    main()
