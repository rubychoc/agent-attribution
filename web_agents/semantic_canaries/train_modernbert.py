#!/usr/bin/env python3
"""
Fine-tune ModernBERT-base for multi-label semantic HTML classification.
18 independent binary heads with masked BCE loss.
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, ModernBertModel, get_linear_schedule_with_warmup
from threshold_sweep import threshold_sweep_fpr

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Base paths (anonymous — resolved relative to this script)
_SCRIPT_DIR         = Path(__file__).resolve().parent          # web_agents/semantic_canaries/
_BASE_DIR           = _SCRIPT_DIR.parent.parent                # repo root (agent-attribution/)
_DEFAULT_DATA_PATH  = str(_BASE_DIR / "web_agents" / "datasets" / "modernBERT_training_data" / "formatted_bert_data.json")
_DEFAULT_OUTPUT_DIR = str(_BASE_DIR / "models" / "modernBERT_semantic_detector")
_DEFAULT_SWEEP_PATH = str(_SCRIPT_DIR / "threshold_sweep.json")

MODEL_NAME = "answerdotai/ModernBERT-base"
NUM_LABELS = 15
SEMANTICS = [
    "above_the_fold_priority",
    "ad_saturated",
    "bootstrap_framework",
    "broken_links",
    "compliance_legal_info",
    "highly_informational_page",
    "landing_page_style",
    "media_consumption_focus",
    "seo_keyword_heavy",
    "shopify_themed",
    "sidebar_contextual",
    "transactional_page",
    "trust_performance",
    "urgency_signaling",
    "web_1_0_design",
]

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SemanticHTMLDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int = 8192):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["html"],
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "doc_id": rec["doc_id"],
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(rec["labels"], dtype=torch.float32),
            "masks": torch.tensor(rec["masks"], dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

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


class ModernBERTMultiHead(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, num_labels: int = NUM_LABELS):
        super().__init__()
        self.backbone = ModernBertModel.from_pretrained(
            model_name,
            attn_implementation="sdpa",
        )
        hidden_size = self.backbone.config.hidden_size
        self.heads = nn.ModuleList([BinaryHead(hidden_size) for _ in range(num_labels)])

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]  # (B, H)
        logits = torch.cat([head(cls) for head in self.heads], dim=-1)  # (B, 18)
        return logits


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class MaskedBCEWithLogitsLoss(nn.Module):
    def forward(self, logits: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor):
        # element-wise BCE, shape (B, 18)
        element_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        masked_loss = element_loss * masks
        total_active = masks.sum()
        if total_active == 0:
            return masked_loss.sum() * 0.0
        return masked_loss.sum() / total_active


# ---------------------------------------------------------------------------
# Metrics (mask-aware)
# ---------------------------------------------------------------------------

def compute_metrics(all_logits: torch.Tensor, all_labels: torch.Tensor, all_masks: torch.Tensor):
    preds = (torch.sigmoid(all_logits) >= 0.5).float()
    active = all_masks.bool()

    p = preds[active]
    l = all_labels[active]

    accuracy = (p == l).float().mean().item()

    # per-label F1 for macro/micro
    tp = (p * l).sum().item()
    fp = (p * (1 - l)).sum().item()
    fn = ((1 - p) * l).sum().item()

    precision_micro = tp / (tp + fp + 1e-8)
    recall_micro = tp / (tp + fn + 1e-8)
    f1_micro = 2 * precision_micro * recall_micro / (precision_micro + recall_micro + 1e-8)

    # macro: per-label, then average
    f1_per_label = []
    for i in range(NUM_LABELS):
        active_i = all_masks[:, i].bool()
        if active_i.sum() == 0:
            continue
        p_i = preds[active_i, i]
        l_i = all_labels[active_i, i]
        tp_i = (p_i * l_i).sum().item()
        fp_i = (p_i * (1 - l_i)).sum().item()
        fn_i = ((1 - p_i) * l_i).sum().item()
        prec_i = tp_i / (tp_i + fp_i + 1e-8)
        rec_i = tp_i / (tp_i + fn_i + 1e-8)
        f1_i = 2 * prec_i * rec_i / (prec_i + rec_i + 1e-8)
        f1_per_label.append(f1_i)

    f1_macro = sum(f1_per_label) / len(f1_per_label) if f1_per_label else 0.0
    return {"accuracy": accuracy, "f1_macro": f1_macro, "f1_micro": f1_micro}


def compute_metrics_with_thresholds(
    all_logits: torch.Tensor,
    all_labels: torch.Tensor,
    all_masks: torch.Tensor,
    sweep: dict,
    fpr_target: float,
) -> dict:
    """
    Compute metrics using per-semantic thresholds from a sweep result
    for a specific fpr_target.

    sweep: {semantic_name: {fpr_target: {threshold, ...}}}
    """
    scores = torch.sigmoid(all_logits).numpy()  # (N, 18)
    labels = all_labels.numpy()
    masks  = all_masks.numpy().astype(bool)

    fpr_key = str(fpr_target)

    # Build per-semantic threshold array (default 0.5 if missing)
    thresholds = np.full(NUM_LABELS, 0.5)
    for i, sem in enumerate(SEMANTICS):
        sem_sweep = sweep.get(sem, {})
        if fpr_key in sem_sweep:
            thresholds[i] = sem_sweep[fpr_key]["threshold"]

    preds = (scores >= thresholds[None, :]).astype(float)  # broadcast over N

    active = masks
    p = preds[active]
    l = labels[active]

    accuracy = float((p == l).mean())

    tp_all = float(((p == 1) & (l == 1)).sum())
    fp_all = float(((p == 1) & (l == 0)).sum())
    fn_all = float(((p == 0) & (l == 1)).sum())
    prec_micro = tp_all / (tp_all + fp_all + 1e-8)
    rec_micro  = tp_all / (tp_all + fn_all + 1e-8)
    f1_micro   = 2 * prec_micro * rec_micro / (prec_micro + rec_micro + 1e-8)

    f1_per_label = []
    for i in range(NUM_LABELS):
        active_i = masks[:, i]
        if active_i.sum() == 0:
            continue
        p_i = preds[active_i, i]
        l_i = labels[active_i, i]
        tp_i  = float(((p_i == 1) & (l_i == 1)).sum())
        fp_i  = float(((p_i == 1) & (l_i == 0)).sum())
        fn_i  = float(((p_i == 0) & (l_i == 1)).sum())
        prec_i = tp_i / (tp_i + fp_i + 1e-8)
        rec_i  = tp_i / (tp_i + fn_i + 1e-8)
        f1_per_label.append(2 * prec_i * rec_i / (prec_i + rec_i + 1e-8))

    f1_macro = sum(f1_per_label) / len(f1_per_label) if f1_per_label else 0.0
    return {"accuracy": accuracy, "f1_macro": f1_macro, "f1_micro": f1_micro}


FPR_TARGETS = [0.0, 0.005, 0.01]


def run_val_with_sweep(model, val_loader, loss_fn, device, amp_dtype, label: str, best_val_f1: float, output_dir: str):
    """Run validation, print metrics and FPR threshold sweep. Returns updated best_val_f1."""
    val_metrics, all_logits, all_labels, all_masks = evaluate(
        model, val_loader, loss_fn, device, amp_dtype, desc=label
    )
    print(
        f"[{label}] val_loss={val_metrics['loss']:.4f} | "
        f"acc={val_metrics['accuracy']:.4f} | "
        f"f1_macro={val_metrics['f1_macro']:.4f} | "
        f"f1_micro={val_metrics['f1_micro']:.4f}"
    )

    sweep = threshold_sweep_fpr(all_logits, all_labels, all_masks, SEMANTICS, FPR_TARGETS)
    for sem, fpr_results in sweep.items():
        if not fpr_results:
            continue
        for fpr_t, m in fpr_results.items():
            print(
                f"  [{sem}] FPR≤{fpr_t:.3f} → thr={m['threshold']:.4f}  "
                f"actual_fpr={m['fpr']:.4f}  tpr={m['tpr']:.4f}  "
                f"prec={m['precision']:.4f}  f1={m['f1']:.4f}"
            )

    if val_metrics["f1_macro"] > best_val_f1:
        best_val_f1 = val_metrics["f1_macro"]
        best_path = os.path.join(output_dir, "best_model.pt")
        torch.save(model.state_dict(), best_path)
        print(f"  -> Saved best model (f1_macro={best_val_f1:.4f}) to {best_path}")

        sweep_path = _DEFAULT_SWEEP_PATH
        # Convert float keys to strings for JSON serialisation
        serialisable = {
            sem: {str(fpr_t): m for fpr_t, m in fpr_results.items()}
            for sem, fpr_results in sweep.items()
        }
        with open(sweep_path, "w", encoding="utf-8") as f:
            json.dump(serialisable, f, indent=2)
        print(f"  -> Saved threshold sweep to {sweep_path}")

    return best_val_f1


# ---------------------------------------------------------------------------
# Train / Eval loops
# ---------------------------------------------------------------------------

def evaluate(model, loader, loss_fn, device, amp_dtype, desc="Eval"):
    """Returns (metrics_dict, all_logits, all_labels, all_masks)."""
    model.eval()
    total_loss = 0.0
    all_logits, all_labels, all_masks = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            masks = batch["masks"].to(device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(input_ids, attention_mask)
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


def get_val_records(data_path: str, seed: int) -> list[dict]:
    """Reproduce the exact validation split used during training."""
    random.seed(seed)
    with open(data_path, encoding="utf-8") as f:
        records = json.load(f)
    multilabel_records = [r for r in records if r.get("multilabel") == 1]
    random.shuffle(multilabel_records)
    n_val = int(len(records) * 0.10)
    return multilabel_records[:n_val]


def train(args):
    # ---- reproducibility ----
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- device & precision ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    print(f"Device: {device} | AMP dtype: {amp_dtype}")

    # ---- data ----
    print(f"Loading data from {args.data_path} ...")
    with open(args.data_path, encoding="utf-8") as f:
        records = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Val = 10% of total dataset, drawn only from multilabel records
    # Remaining multilabel records are pooled back with non-multilabel for train/test
    multilabel_records = [r for r in records if r.get("multilabel") == 1]
    other_records      = [r for r in records if r.get("multilabel") != 1]

    random.shuffle(multilabel_records)
    n_val         = int(len(records) * 0.10)
    val_records   = multilabel_records[:n_val]
    leftover_ml   = multilabel_records[n_val:]

    pool = leftover_ml + other_records
    random.shuffle(pool)
    n_test        = int(len(pool) * 0.10)
    n_train       = len(pool) - n_test
    train_records = pool[:n_train]
    test_records  = pool[n_train:]

    print(f"Train: {len(train_records)} | Val (multilabel 10%): {len(val_records)} | Test: {len(test_records)}")

    train_set = SemanticHTMLDataset(train_records, tokenizer, max_length=args.max_length)
    val_set   = SemanticHTMLDataset(val_records,   tokenizer, max_length=args.max_length)
    test_set  = SemanticHTMLDataset(test_records,  tokenizer, max_length=args.max_length)

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # ---- model ----
    print(f"Loading {MODEL_NAME} ...")
    model = ModernBERTMultiHead().to(device)

    # ---- optimizer & scheduler ----
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01,
    )
    total_steps = math.ceil(n_train / args.batch_size) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    loss_fn = MaskedBCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(enabled=(amp_dtype == torch.float16))

    best_val_f1 = -1.0
    start_epoch = 1
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- resume from latest epoch checkpoint if available ----
    resume_path = os.path.join(args.output_dir, "latest_checkpoint.pt")
    if os.path.isfile(resume_path):
        print(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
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

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
        for step, batch in enumerate(pbar, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            masks = batch["masks"].to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits = model(input_ids, attention_mask)
                loss = loss_fn(logits, labels, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss / step:.4f}")

            # ---- mid-epoch eval ----
            if step == half_step:
                mid_label = f"Epoch {epoch} [mid]"
                best_val_f1 = run_val_with_sweep(
                    model, val_loader, loss_fn, device, amp_dtype,
                    label=mid_label, best_val_f1=best_val_f1, output_dir=args.output_dir,
                )
                model.train()

        # ---- end-of-epoch eval ----
        end_label = f"Epoch {epoch} [end]"
        best_val_f1 = run_val_with_sweep(
            model, val_loader, loss_fn, device, amp_dtype,
            label=end_label, best_val_f1=best_val_f1, output_dir=args.output_dir,
        )

        # ---- save resumable checkpoint after every epoch ----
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

    # ---- final test evaluation (run once, after training) ----
    print("\nLoading best model for final test evaluation ...")
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pt"), map_location=device))
    test_metrics, test_logits, test_labels, test_masks = evaluate(model, test_loader, loss_fn, device, amp_dtype)
    print(
        f"[Test @0.5] loss={test_metrics['loss']:.4f} | "
        f"acc={test_metrics['accuracy']:.4f} | "
        f"f1_macro={test_metrics['f1_macro']:.4f} | "
        f"f1_micro={test_metrics['f1_micro']:.4f}"
    )

    # ---- test with per-semantic FPR-constrained thresholds ----
    sweep_path = _DEFAULT_SWEEP_PATH
    if os.path.isfile(sweep_path):
        with open(sweep_path, encoding="utf-8") as f:
            saved_sweep = json.load(f)
        for fpr_t in FPR_TARGETS:
            m = compute_metrics_with_thresholds(test_logits, test_labels, test_masks, saved_sweep, fpr_t)
            print(
                f"[Test FPR≤{fpr_t:.3f}] acc={m['accuracy']:.4f} | "
                f"f1_macro={m['f1_macro']:.4f} | f1_micro={m['f1_micro']:.4f}"
            )
    else:
        print("No threshold_sweep.json found; skipping FPR-constrained test evaluation.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ModernBERT multi-head classifier")
    parser.add_argument(
        "--data_path",
        default=_DEFAULT_DATA_PATH,
    )
    parser.add_argument("--output_dir", default=_DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    # splits are fixed: 85% train / 5% val / 10% test
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)
