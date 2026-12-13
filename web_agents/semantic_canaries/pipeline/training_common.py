"""Training utilities inherited from the superseded 15-label experiment.

The masked loss, the two metric helpers, the FPR target list and the per-class
threshold sweep -- the entire surface `train_modernbert_chunks.py` and
`threshold_sweep_chunks.py` imported from the old `web_agents/semantic_canaries/`
before this folder took that name. None of it is taxonomy-specific: every
function works on whatever label count it is handed.

These are COPIES, not imports. The 15-label experiment they came from -- a
different taxonomy, a truncating detector, an 8k-document negative pool -- was
removed when the topical run replaced it, so there is no longer an original to
import from and nothing that can drift out from under them. They are reproduced
verbatim from the last commit that carried it, agent-attribution @ 07408f4:

    web_agents/semantic_canaries/train_modernbert.py:113  MaskedBCEWithLogitsLoss
    web_agents/semantic_canaries/train_modernbert.py:128  compute_metrics
    web_agents/semantic_canaries/train_modernbert.py:176  compute_metrics_with_thresholds
    web_agents/semantic_canaries/train_modernbert.py:246  FPR_TARGETS
    web_agents/semantic_canaries/threshold_sweep.py:37    _fpr_sweep_single
    web_agents/semantic_canaries/threshold_sweep.py:82    threshold_sweep_fpr

Those paths name the DELETED folder, not this one. `git show 07408f4:<path>`
recovers any of them.

ONE DELIBERATE CHANGE. In the originals, `compute_metrics*` close over the
module-level `SEMANTICS`/`NUM_LABELS` that `train_modernbert.py` built from its
own 15-key codebook. Left that way, a copy living here would silently report a
15-label taxonomy against 28 heads. They are bound instead to `../labels.py`,
this section's single source of label order, which re-asserts that order against
the checkpoint at import.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from semantics import LABELS as SEMANTICS, MODEL_NAME  # noqa: E402,F401

NUM_LABELS = len(SEMANTICS)



FPR_TARGETS = [0.0, 0.005, 0.01]


class MaskedBCEWithLogitsLoss(nn.Module):
    def forward(self, logits: torch.Tensor, labels: torch.Tensor, masks: torch.Tensor):
        # element-wise BCE, shape (B, 18)
        element_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        masked_loss = element_loss * masks
        total_active = masks.sum()
        if total_active == 0:
            return masked_loss.sum() * 0.0
        return masked_loss.sum() / total_active


def compute_metrics(all_logits: torch.Tensor, all_labels: torch.Tensor, all_masks: torch.Tensor):
    preds = (torch.sigmoid(all_logits) >= 0.5).float()
    active = all_masks.bool()

    p = preds[active]
    l = all_labels[active]

    accuracy = (p == l).float().mean().item()

    # micro
    tp = (p * l).sum().item()
    fp = (p * (1 - l)).sum().item()
    fn = ((1 - p) * l).sum().item()

    precision_micro = tp / (tp + fp + 1e-8)
    recall_micro = tp / (tp + fn + 1e-8)
    f1_micro = 2 * precision_micro * recall_micro / (precision_micro + recall_micro + 1e-8)

    # macro: per-label, then average
    per_semantic: dict[str, dict] = {}
    f1_per_label = []
    for i, sem in enumerate(SEMANTICS):
        active_i = all_masks[:, i].bool()
        support_i = int(active_i.sum().item())
        if support_i == 0:
            continue
        p_i = preds[active_i, i]
        l_i = all_labels[active_i, i]
        tp_i = (p_i * l_i).sum().item()
        fp_i = (p_i * (1 - l_i)).sum().item()
        fn_i = ((1 - p_i) * l_i).sum().item()
        prec_i = tp_i / (tp_i + fp_i + 1e-8)
        rec_i = tp_i / (tp_i + fn_i + 1e-8)
        f1_i = 2 * prec_i * rec_i / (prec_i + rec_i + 1e-8)
        acc_i = float((p_i == l_i).float().mean().item())
        f1_per_label.append(f1_i)
        per_semantic[sem] = {
            "precision": prec_i,
            "recall": rec_i,
            "f1": f1_i,
            "accuracy": acc_i,
            "support": support_i,
        }

    f1_macro = sum(f1_per_label) / len(f1_per_label) if f1_per_label else 0.0
    return {"accuracy": accuracy, "f1_macro": f1_macro, "f1_micro": f1_micro, "per_semantic": per_semantic}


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

    per_semantic: dict[str, dict] = {}
    f1_per_label = []
    for i, sem in enumerate(SEMANTICS):
        active_i = masks[:, i]
        support_i = int(active_i.sum())
        if support_i == 0:
            continue
        p_i = preds[active_i, i]
        l_i = labels[active_i, i]
        tp_i  = float(((p_i == 1) & (l_i == 1)).sum())
        fp_i  = float(((p_i == 1) & (l_i == 0)).sum())
        fn_i  = float(((p_i == 0) & (l_i == 1)).sum())
        prec_i = tp_i / (tp_i + fp_i + 1e-8)
        rec_i  = tp_i / (tp_i + fn_i + 1e-8)
        f1_i = 2 * prec_i * rec_i / (prec_i + rec_i + 1e-8)
        acc_i = float((p_i == l_i).mean())
        f1_per_label.append(f1_i)
        per_semantic[sem] = {
            "precision": prec_i,
            "recall": rec_i,
            "f1": f1_i,
            "accuracy": acc_i,
            "support": support_i,
        }

    f1_macro = sum(f1_per_label) / len(f1_per_label) if f1_per_label else 0.0
    return {"accuracy": accuracy, "f1_macro": f1_macro, "f1_micro": f1_micro, "per_semantic": per_semantic}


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
    semantics: list[str],
    fpr_targets: list[float] = (0.0, 0.005, 0.01),
) -> dict:
    """
    Per-semantic threshold sweep, calibrated on the label vector alone.

    Masks are deliberately not consulted here. A mask records whether we chose to
    *train* on a position; the label records what the document is held to contain.
    Evaluation is a claim about the latter, so every row counts — including ones
    abstained on during training.

    Returns: {semantic_name: {fpr_target: {threshold, fpr, tpr, precision, f1}}}
    """
    scores = torch.sigmoid(all_logits).numpy()  # (N, C)
    labels = all_labels.numpy()                  # (N, C)

    results = {}
    for i, sem in enumerate(semantics):
        results[sem] = _fpr_sweep_single(scores[:, i], labels[:, i], list(fpr_targets))
    return results
