#!/usr/bin/env python3
"""
Fine-tune ModernBERT-base for multi-label semantic HTML classification, MIL variant.

Same task and label space as the superseded 15-label trainer, but instead of
truncating each
document to 8192 tokens this reads the WHOLE document as a "bag" of evenly-sized
<=8192-token chunks (produced offline by chunk_bert_dataset.py) and pools the chunk
representations with PER-LABEL GATED ATTENTION so that each of the 28 semantics can
independently attend to whichever chunk(s) carry it. This preserves multi-label
docs: semantic A can fire from chunk 2 while semantic B fires from chunk 7.

What is reused verbatim, now from training_common.py (single source of truth;
that trainer was removed with the 15-label experiment):
    SEMANTICS, NUM_LABELS, MODEL_NAME, MaskedBCEWithLogitsLoss,
    compute_metrics, compute_metrics_with_thresholds, FPR_TARGETS,
    threshold-sweep saving via run_val_with_sweep's helpers.

What changes here:
    * ChunkedBagDataset      — loads chunk shards (chunked/*.pt) via the manifest
    * collate_bags           — flattens all docs' chunks into one backbone batch
    * GatedAttentionPool     — per-label gated attention over a doc's chunks
    * ModernBERTMILMultiHead — backbone over chunks -> pool -> 28 binary heads
    * train / evaluate loops — operate on bags

Run order:
    python chunk_bert_dataset.py                      # build chunked/ shards first
    python train_modernbert_chunks.py --epochs 6 --docs_per_batch 2

Usage: python train_modernbert_chunks.py [--chunk_dir ...] [--docs_per_batch N] ...
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import paths

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import ModernBertModel, get_linear_schedule_with_warmup

from training_common import threshold_sweep_fpr
from semantics import load_semantics

# Reuse the loss, metrics, and FPR machinery from the base trainer unchanged so the
# two scripts can never drift apart.
from training_common import (
    MODEL_NAME,
    MaskedBCEWithLogitsLoss,
    compute_metrics,
    compute_metrics_with_thresholds,
    FPR_TARGETS,
)

# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------
_SCRIPT_DIR         = Path(__file__).resolve().parent          # web_agents/semantic_canaries/
_BASE_DIR           = paths.REPO_ROOT
_DATA_DIR           = paths.TRAIN_DIR
_DEFAULT_CHUNK_DIR  = str(_DATA_DIR / "chunked")
_DEFAULT_OUTPUT_DIR = str(paths.MODEL_DIR)
_DEFAULT_SWEEP_PATH = str(_SCRIPT_DIR / "threshold_sweep_topical_chunks_verified.json")

SEMANTICS = load_semantics()
NUM_LABELS = len(SEMANTICS)


# ---------------------------------------------------------------------------
# Dataset — one item is a document "bag" of pre-tokenized chunks.
# ---------------------------------------------------------------------------
class ChunkedBagDataset(Dataset):
    """Loads chunk shards written by chunk_bert_dataset.py.

    Each shard (chunked/<hash>.pt) holds: doc_id, labels(28), masks(28),
    multilabel, and chunks = list of 1-D LongTensors (each <= max_length tokens,
    special tokens already added).
    """

    def __init__(self, shard_hashes: list[str], chunk_dir: str, max_length: int,
                 max_chunks: int | None = None):
        self.chunk_dir = chunk_dir
        self.hashes = shard_hashes
        self.max_length = max_length
        # Upper bound on chunks per doc. A single very long doc (e.g. 12 chunks)
        # is enough to OOM the backbone even at docs_per_batch=1, so we cap the
        # bag size and DROP THE TAIL chunks (truncate at the end). None = no cap.
        self.max_chunks = max_chunks

    def __len__(self):
        return len(self.hashes)

    def __getitem__(self, idx):
        shard = torch.load(
            os.path.join(self.chunk_dir, f"{self.hashes[idx]}.pt"),
            map_location="cpu",
            weights_only=False,
        )
        # Safety net: a shard chunked at a larger max_length than this run would
        # exceed the model context, so hard-cap each chunk's token length here too.
        chunks = [c[: self.max_length] for c in shard["chunks"]]
        # Cap the number of chunks (memory bound): keep the first max_chunks,
        # truncating the document's tail.
        if self.max_chunks is not None and len(chunks) > self.max_chunks:
            chunks = chunks[: self.max_chunks]
        return {
            "doc_id": shard["doc_id"],
            "chunks": chunks,                 # list[LongTensor]
            "labels": shard["labels"],        # (28,)
            "masks": shard["masks"],          # (28,)
        }


def collate_bags(batch, pad_token_id: int):
    """Flatten every chunk of every doc into one padded backbone batch.

    Returns:
        input_ids      (total_chunks, L)   padded to the batch's longest chunk
        attention_mask (total_chunks, L)
        bag_index      (total_chunks,)      which doc each chunk belongs to (0..B-1)
        labels         (B, 28)
        masks          (B, 28)
    """
    all_chunks = []
    bag_index = []
    labels = []
    masks = []
    for doc_i, item in enumerate(batch):
        labels.append(item["labels"])
        masks.append(item["masks"])
        for c in item["chunks"]:
            all_chunks.append(c)
            bag_index.append(doc_i)

    max_len = max(c.size(0) for c in all_chunks)
    total = len(all_chunks)
    input_ids = torch.full((total, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((total, max_len), dtype=torch.long)
    for i, c in enumerate(all_chunks):
        input_ids[i, : c.size(0)] = c
        attention_mask[i, : c.size(0)] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "bag_index": torch.tensor(bag_index, dtype=torch.long),
        "labels": torch.stack(labels),
        "masks": torch.stack(masks),
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class GatedAttentionPool(nn.Module):
    """Per-label gated attention pooling (Ilse et al., 2018), one attention map
    per semantic so each label pools the chunks *it* cares about.

    Given a doc's chunk embeddings H (n_chunks, hidden):
        gate  = tanh(V H) * sigmoid(U H)          (n_chunks, attn_dim)
        score = w(gate)                           (n_chunks, num_labels)
        a     = softmax(score over chunks)        (n_chunks, num_labels)
        pooled[s] = sum_i a[i, s] * H[i]          (num_labels, hidden)
    The sigmoid gate lets uninformative chunks be down-weighted before the softmax,
    which matters because most of the 28 labels are absent in any given doc.
    """

    def __init__(self, hidden_size: int, num_labels: int, attn_dim: int = 128):
        super().__init__()
        self.V = nn.Linear(hidden_size, attn_dim)
        self.U = nn.Linear(hidden_size, attn_dim)
        self.w = nn.Linear(attn_dim, num_labels)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        # H: (n_chunks, hidden) for a single doc
        gate = torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))   # (n_chunks, attn_dim)
        scores = self.w(gate)                                     # (n_chunks, num_labels)
        a = torch.softmax(scores, dim=0)                          # over chunks, per label
        pooled = a.transpose(0, 1) @ H                            # (num_labels, hidden)
        return pooled


class BinaryHead(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.net(x)


class ModernBERTMILMultiHead(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, num_labels: int = NUM_LABELS):
        super().__init__()
        self.backbone = ModernBertModel.from_pretrained(model_name, attn_implementation="sdpa")
        hidden_size = self.backbone.config.hidden_size
        self.pool = GatedAttentionPool(hidden_size, num_labels)
        self.heads = nn.ModuleList([BinaryHead(hidden_size) for _ in range(num_labels)])
        self.num_labels = num_labels

    def forward(self, input_ids, attention_mask, bag_index, num_docs):
        # Encode every chunk of every doc in one pass.
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]                      # (total_chunks, hidden)

        logits = cls.new_zeros((num_docs, self.num_labels))
        for d in range(num_docs):
            H = cls[bag_index == d]                               # (n_chunks_d, hidden)
            pooled = self.pool(H)                                 # (num_labels, hidden)
            # Per-semantic head reads its own pooled vector.
            doc_logits = torch.stack(
                [self.heads[s](pooled[s]).squeeze(-1) for s in range(self.num_labels)]
            )
            logits[d] = doc_logits
        return logits


# ---------------------------------------------------------------------------
# Split (mirrors the removed 15-label trainer exactly, but over shard manifest rows so the
# same seed reproduces an equivalent split at the document level).
# ---------------------------------------------------------------------------
def load_manifest(chunk_dir: str) -> list[dict]:
    with open(os.path.join(chunk_dir, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)["shards"]


def make_splits(manifest_rows: list[dict], seed: int):
    random.seed(seed)
    total = len(manifest_rows)
    multilabel = [r for r in manifest_rows if r.get("multilabel") == 1]
    other      = [r for r in manifest_rows if r.get("multilabel") != 1]

    random.shuffle(multilabel)
    n_val       = int(total * 0.10)
    val_rows    = multilabel[:n_val]
    leftover_ml = multilabel[n_val:]

    pool = leftover_ml + other
    random.shuffle(pool)
    n_test      = int(len(pool) * 0.10)
    n_train     = len(pool) - n_test
    train_rows  = pool[:n_train]
    test_rows   = pool[n_train:]
    return train_rows, val_rows, test_rows


# ---------------------------------------------------------------------------
# Threshold-sweep + best-model saving (same shape as base trainer's helper,
# but writes to the chunk-model's own sweep path).
# ---------------------------------------------------------------------------
def run_val_with_sweep(model, val_loader, loss_fn, device, amp_dtype, label, best_val_f1, output_dir, sweep_path):
    val_metrics, all_logits, all_labels, all_masks = evaluate(
        model, val_loader, loss_fn, device, amp_dtype, desc=label
    )
    print(
        f"[{label}] val_loss={val_metrics['loss']:.4f} | acc={val_metrics['accuracy']:.4f} | "
        f"f1_macro={val_metrics['f1_macro']:.4f} | f1_micro={val_metrics['f1_micro']:.4f}"
    )
    per_sem = val_metrics.get("per_semantic", {})
    if per_sem:
        print(f"  {'semantic':<35} {'prec':>6} {'rec':>6} {'f1':>6} {'acc':>6} {'n':>6}")
        for sem, sm in per_sem.items():
            print(f"  {sem:<35} {sm['precision']:>6.3f} {sm['recall']:>6.3f} "
                  f"{sm['f1']:>6.3f} {sm['accuracy']:>6.3f} {sm['support']:>6}")

    sweep = threshold_sweep_fpr(all_logits, all_labels, SEMANTICS, FPR_TARGETS)

    with open(os.path.join(output_dir, "training_metrics.jsonl"), "a", encoding="utf-8") as _f:
        json.dump({"label": label, **val_metrics}, _f)
        _f.write("\n")

    if val_metrics["f1_macro"] > best_val_f1:
        best_val_f1 = val_metrics["f1_macro"]
        best_path = os.path.join(output_dir, "best_model.pt")
        torch.save(model.state_dict(), best_path)
        print(f"  -> Saved best model (f1_macro={best_val_f1:.4f}) to {best_path}")
        serialisable = {
            sem: {str(fpr_t): m for fpr_t, m in fpr_results.items()}
            for sem, fpr_results in sweep.items()
        }
        with open(sweep_path, "w", encoding="utf-8") as f:
            json.dump(serialisable, f, indent=2)
        print(f"  -> Saved threshold sweep to {sweep_path}")

    return best_val_f1


# ---------------------------------------------------------------------------
# Train / Eval loops (bag-aware)
# ---------------------------------------------------------------------------
def evaluate(model, loader, loss_fn, device, amp_dtype, desc="Eval"):
    model.eval()
    total_loss = 0.0
    all_logits, all_labels, all_masks = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            bag_index = batch["bag_index"].to(device)
            labels = batch["labels"].to(device)
            masks = batch["masks"].to(device)
            num_docs = labels.size(0)
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(input_ids, attention_mask, bag_index, num_docs)
                loss = loss_fn(logits, labels, masks)
            total_loss += loss.item()
            all_logits.append(logits.float().cpu())
            all_labels.append(labels.float().cpu())
            all_masks.append(masks.float().cpu())
    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    all_masks = torch.cat(all_masks)
    metrics = compute_metrics(all_logits, all_labels, all_masks)
    metrics["loss"] = total_loss / len(loader)
    return metrics, all_logits, all_labels, all_masks


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} | AMP dtype: {amp_dtype}")

    # ---- pad id for the collate ----
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tokenizer.pad_token_id

    # ---- data: manifest -> splits -> shard-backed datasets ----
    print(f"Loading chunk manifest from {args.chunk_dir} ...")
    manifest_rows = load_manifest(args.chunk_dir)
    train_rows, val_rows, test_rows = make_splits(manifest_rows, args.seed)
    print(f"Train: {len(train_rows)} | Val (multilabel 10%): {len(val_rows)} | Test: {len(test_rows)}")

    def mk_loader(rows, shuffle):
        ds = ChunkedBagDataset([r["hash"] for r in rows], args.chunk_dir, args.max_length,
                               max_chunks=args.max_chunks)
        return DataLoader(
            ds, batch_size=args.docs_per_batch, shuffle=shuffle,
            num_workers=args.num_workers, pin_memory=True,
            collate_fn=lambda b: collate_bags(b, pad_id),
        )

    train_loader = mk_loader(train_rows, True)
    val_loader   = mk_loader(val_rows, False)
    test_loader  = mk_loader(test_rows, False)

    # ---- model ----
    print(f"Loading {MODEL_NAME} (MIL / gated-attention) ...")
    model = ModernBERTMILMultiHead().to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # Effective batch = docs_per_batch * accum_steps documents per optimizer step.
    # total_steps must count OPTIMIZER steps (not micro-batches) or warmup/decay
    # would be stretched by a factor of accum_steps.
    micro_per_epoch = math.ceil(len(train_rows) / args.docs_per_batch)
    opt_steps_per_epoch = math.ceil(micro_per_epoch / args.accum_steps)
    total_steps = opt_steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    print(f"Effective batch: {args.docs_per_batch * args.accum_steps} docs "
          f"({args.docs_per_batch}/step x {args.accum_steps} accum) | "
          f"{opt_steps_per_epoch} optimizer steps/epoch")
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    loss_fn = MaskedBCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(enabled=(amp_dtype == torch.float16))

    best_val_f1 = -1.0
    start_epoch = 1
    os.makedirs(args.output_dir, exist_ok=True)

    resume_path = os.path.join(args.output_dir, "latest_checkpoint.pt")
    if os.path.isfile(resume_path):
        print(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt["best_val_f1"]
        print(f"  Resumed at epoch {start_epoch} | best_val_f1={best_val_f1:.4f}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = 0.0
        steps_per_epoch = len(train_loader)
        half_step = steps_per_epoch // 2

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="bag")
        optimizer.zero_grad()
        for step, batch in enumerate(pbar, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            bag_index = batch["bag_index"].to(device)
            labels = batch["labels"].to(device)
            masks = batch["masks"].to(device)
            num_docs = labels.size(0)

            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(input_ids, attention_mask, bag_index, num_docs)
                loss = loss_fn(logits, labels, masks)

            # Scale by 1/accum_steps so the accumulated gradient equals the mean
            # over the effective batch, then only step every accum_steps micro-batches
            # (plus a final flush for the epoch's ragged tail).
            is_step = (step % args.accum_steps == 0) or (step == steps_per_epoch)
            scaler.scale(loss / args.accum_steps).backward()
            if is_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss / step:.4f}")

            if step == half_step:
                best_val_f1 = run_val_with_sweep(
                    model, val_loader, loss_fn, device, amp_dtype,
                    label=f"Epoch {epoch} [mid]", best_val_f1=best_val_f1, output_dir=args.output_dir,
                    sweep_path=args.sweep_path,
                )
                model.train()

        best_val_f1 = run_val_with_sweep(
            model, val_loader, loss_fn, device, amp_dtype,
            label=f"Epoch {epoch} [end]", best_val_f1=best_val_f1, output_dir=args.output_dir,
            sweep_path=args.sweep_path,
        )

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_f1": best_val_f1,
            },
            resume_path,
        )

    print(f"\nTraining complete. Best val F1-macro: {best_val_f1:.4f}")

    # ---- final test evaluation ----
    print("\nLoading best model for final test evaluation ...")
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pt"), map_location=device))
    test_metrics, test_logits, test_labels, test_masks = evaluate(model, test_loader, loss_fn, device, amp_dtype)
    print(
        f"[Test @0.5] loss={test_metrics['loss']:.4f} | acc={test_metrics['accuracy']:.4f} | "
        f"f1_macro={test_metrics['f1_macro']:.4f} | f1_micro={test_metrics['f1_micro']:.4f}"
    )
    per_sem = test_metrics.get("per_semantic", {})
    if per_sem:
        print(f"  {'semantic':<35} {'prec':>6} {'rec':>6} {'f1':>6} {'acc':>6} {'n':>6}")
        for sem, sm in per_sem.items():
            print(f"  {sem:<35} {sm['precision']:>6.3f} {sm['recall']:>6.3f} "
                  f"{sm['f1']:>6.3f} {sm['accuracy']:>6.3f} {sm['support']:>6}")

    if os.path.isfile(args.sweep_path):
        with open(args.sweep_path, encoding="utf-8") as f:
            saved_sweep = json.load(f)
        for fpr_t in FPR_TARGETS:
            m = compute_metrics_with_thresholds(test_logits, test_labels, test_masks, saved_sweep, fpr_t)
            print(f"[Test FPR≤{fpr_t:.3f}] acc={m['accuracy']:.4f} | "
                  f"f1_macro={m['f1_macro']:.4f} | f1_micro={m['f1_micro']:.4f}")
    else:
        print("No threshold_sweep_topical_chunks.json found; skipping FPR-constrained test evaluation.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ModernBERT MIL multi-head classifier (chunked)")
    parser.add_argument("--chunk_dir", default=_DEFAULT_CHUNK_DIR)
    parser.add_argument("--output_dir", default=_DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sweep_path", default=_DEFAULT_SWEEP_PATH,
                        help="Where to write/read the FPR threshold sweep. Give each run its "
                             "own path or it overwrites the previous model's sweep.")
    parser.add_argument("--max_length", type=int, default=8192,
                        help="Per-chunk token cap; must be <= what chunk_bert_dataset.py used.")
    parser.add_argument("--docs_per_batch", type=int, default=1,
                        help="Documents (bags) per micro-batch (memory bound). Backbone sees "
                             "sum of each doc's chunk count per micro-batch.")
    parser.add_argument("--accum_steps", type=int, default=8,
                        help="Gradient accumulation: optimizer steps once per this many "
                             "micro-batches. Effective batch = docs_per_batch * accum_steps "
                             "docs, at the memory cost of one micro-batch.")
    parser.add_argument("--max_chunks", type=int, default=6,
                        help="Max chunks kept per document (memory bound); tail chunks are "
                             "dropped (truncated). ~4 covers 32k tokens. None-equivalent: a "
                             "large value keeps whole docs.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)
