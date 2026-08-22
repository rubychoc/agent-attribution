#!/usr/bin/env python3
"""Recover the detector's chunking config, which the weights don't record.

The pooling architecture is pinned by parameter shapes, but chunk size, chunk
cap, and how a chunk becomes a single vector are free. This scores a sample of
marked documents under each candidate config and scores the config by:

  mean AUC   per-label AUC of the sigmoid score against `semantics_original`
  shuffled   the same under a random head permutation, as a floor
  f1 vs sem  agreement between labels firing at fpr=0.01 and the `semantics`
             field, which tells us whether Eyal's verifier was this detector

A correct config should stand well clear of the shuffled floor. If none does,
the head order or the pooling reconstruction is wrong and we need his training
script rather than more guessing.
"""
import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import labels as L
import model as M


def auc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Rank-based AUC. None when one class is absent."""
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def per_label_auc(scores: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    out = {}
    for j, label in enumerate(L.LABELS):
        a = auc(scores[:, j], truth[:, j])
        if a is not None:
            out[label] = a
    return out


STRIP_HTML = False


def score_all(records, model, tokenizer, device, chunk_tokens, max_chunks, chunk_embed):
    texts = [r.get("html") or "" for r in records]
    if STRIP_HTML:
        texts = [M.clean_html(t) for t in texts]
    return np.stack([
        M.score_document(model, tokenizer, t, device,
                         chunk_tokens, max_chunks, chunk_embed).cpu().numpy()
        for t in texts
    ])


def evaluate(records, truth, verified, model, tokenizer, device,
             chunk_tokens, max_chunks, chunk_embed, thr):
    scores = score_all(records, model, tokenizer, device,
                       chunk_tokens, max_chunks, chunk_embed)
    # AUC against `semantics_original` is capped by generation failures: a label
    # the generator never managed to plant *should* not fire. AUC against
    # `semantics` is the sharper config signal, since those labels are the ones
    # the document is supposed to actually carry.
    aucs = per_label_auc(scores, truth)
    aucs_verified = per_label_auc(scores, verified)
    fired = scores >= thr[None, :]
    tp = float((fired & verified).sum())
    return {
        "mean_auc": float(np.mean(list(aucs.values()))),
        "min_auc": float(np.min(list(aucs.values()))),
        "mean_auc_verified": float(np.mean(list(aucs_verified.values()))),
        "f1_vs_semantics": 2 * tp / max(fired.sum() + verified.sum(), 1),
        # Recall is what the m-of-k rule actually consumes: the sweep reports
        # ~0.9 per-label TPR at fpr=0.01 on the val split, so a correct config
        # should land near that here too.
        "recall_vs_semantics": tp / max(float(verified.sum()), 1),
        "mean_fired": float(fired.sum(axis=1).mean()),
        "mean_verified": float(verified.sum(axis=1).mean()),
    }, scores, aucs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path,
                    default=Path("/mnt/new_groups/yisroel_dtgroup/Users/rubencho"
                                 "/eyal_new_model/3_semantics.json"))
    ap.add_argument("--limit", type=int, default=250)
    ap.add_argument("--fpr-target", type=float, default=0.01)
    ap.add_argument("--chunk-tokens", type=int, nargs="+",
                    default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--max-chunks", type=int, nargs="+", default=[16])
    ap.add_argument("--chunk-embed", nargs="+", default=["cls", "mean"])
    ap.add_argument("--neg-input", type=Path, default=None,
                    help="corpus shard for the calibration check: the sweep's "
                         "thresholds were set so ~fpr_target of val negatives "
                         "exceed them, so realized FPR on real negatives should "
                         "land near the target under the right config")
    ap.add_argument("--neg-limit", type=int, default=400)
    ap.add_argument("--strip-html", action="store_true",
                    help="drop script/style/comments before scoring")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    global STRIP_HTML
    STRIP_HTML = args.strip_html

    records = json.loads(args.input.read_text())[: args.limit]
    n, c = len(records), len(L.LABELS)
    truth = np.zeros((n, c), dtype=bool)
    verified = np.zeros((n, c), dtype=bool)
    for i, rec in enumerate(records):
        for label in rec["semantics_original"]:
            truth[i, L.INDEX[label]] = True
        for label in rec["semantics"]:
            verified[i, L.INDEX[label]] = True

    negatives = []
    if args.neg_input:
        with args.neg_input.open(encoding="utf-8") as fh:
            for line in fh:
                negatives.append(json.loads(line))
                if len(negatives) >= args.neg_limit:
                    break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(L.MODEL_NAME)
    model = M.load(device)
    thr = np.array(L.thresholds(args.fpr_target), dtype=np.float32)
    print(f"[probe] {n} docs, {len(negatives)} negatives, {c} labels, "
          f"device={device}", flush=True)

    rng = random.Random(args.seed)
    perm = list(range(c))
    rng.shuffle(perm)

    rows = []
    best = None
    for ct, mc, ce in itertools.product(args.chunk_tokens, args.max_chunks,
                                        args.chunk_embed):
        stats, scores, aucs = evaluate(records, truth, verified, model, tokenizer,
                                       device, ct, mc, ce, thr)
        stats["shuffled_auc"] = float(
            np.mean(list(per_label_auc(scores[:, perm], truth).values()))
        )
        if negatives:
            neg_scores = score_all(negatives, model, tokenizer, device, ct, mc, ce)
            stats["realized_neg_fpr"] = float((neg_scores >= thr[None, :]).mean())
        stats.update(chunk_tokens=ct, max_chunks=mc, chunk_embed=ce)
        rows.append(stats)
        calib = (f" neg_fpr={stats['realized_neg_fpr']:.4f}"
                 if "realized_neg_fpr" in stats else "")
        print(f"  chunk={ct:<5} cap={mc:<3} embed={ce:<5} "
              f"auc={stats['mean_auc']:.3f} (shuffled {stats['shuffled_auc']:.3f}) "
              f"auc_verified={stats['mean_auc_verified']:.3f} "
              f"recall_sem={stats['recall_vs_semantics']:.3f} "
              f"f1_sem={stats['f1_vs_semantics']:.3f} "
              f"fired/doc={stats['mean_fired']:.2f}{calib}", flush=True)
        if best is None or stats["mean_auc_verified"] > best[0]["mean_auc_verified"]:
            best = (stats, aucs)

    print("\n[probe] best config:")
    print(json.dumps(best[0], indent=2))
    print("\n[probe] per-label AUC under the best config:")
    for label, a in sorted(best[1].items(), key=lambda kv: -kv[1]):
        print(f"  {label:<32} {a:.3f}")

    Path("results").mkdir(exist_ok=True)
    Path("results/config_probe.json").write_text(json.dumps(rows, indent=2))
    print("\n[probe] wrote results/config_probe.json")


if __name__ == "__main__":
    main()
