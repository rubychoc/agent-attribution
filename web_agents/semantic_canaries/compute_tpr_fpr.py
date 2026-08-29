#!/usr/bin/env python3
"""Document-level attribution rates for the defender and the full-knowledge attacker.

Both parties run the same detector. They differ only in what they can count.

    defender   knows its canary set G, flags a document when >= m of G fire
    attacker   does not know G, so all it can do is flag any document where
               >= m labels fire, whatever they are

Since fired ∩ G is a subset of fired, the attacker flags a superset of what the
defender flags: it never misses a marked document the defender catches, and it
pays for that with every semantically rich page in the corpus.

    TPR_def(m) = P_pos ( |fired ∩ G|  >= m )
    TPR_att(m) = P_pos ( |fired|      >= m )
    FPR_def(m) = P_neg,G ( |fired ∩ G| >= m )   over every (negative, canary) pair
    FPR_att(m) = P_neg ( |fired|      >= m )

FPR_def needs a canary to test each negative against, so every negative is
scored against every positive's G and the result averaged. That is the honest
"how often does an unrelated page look like *this specific* canary" rate; the
published figure never computed it, reporting the attacker rule for both.

Binning
-------
G is the `semantics` field, which is what survived relabeling, so a document in
`7_semantics.json` usually carries fewer than 7 canaries. Two ways to bin:

  --bin-by file      one panel per source file, k from its name, every document
                     in the denominator. Honest but TPR is capped at
                     P(|G| >= m), which collapses the high-m end.
  --bin-by verified  pool every file and bucket by how many canaries actually
                     verified. Each panel is then a real "planted and confirmed
                     k canaries" cell, at the cost of thin high-k buckets.
"""
import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

import labels as L


def load_scores(prefix: Path) -> tuple[np.ndarray, list[str]]:
    scores = np.load(L.with_ext(prefix, ".npy")).astype(np.float32)
    ids = json.loads(L.with_ext(prefix, ".ids.json").read_text())
    if len(ids) != len(scores):
        raise SystemExit(f"[fatal] {prefix}: {len(scores)} scores vs {len(ids)} ids")
    return scores, ids


def pack(fired: np.ndarray) -> np.ndarray:
    """(N, 28) bool -> (N,) uint32 bitmask."""
    weights = 1 << np.arange(fired.shape[1], dtype=np.uint32)
    return (fired.astype(np.uint32) * weights).sum(axis=1, dtype=np.uint32)


def survival(counts: np.ndarray, k: int, total: int) -> list[float]:
    """P(count >= m) for m = 1..k."""
    histogram = np.bincount(counts.ravel(), minlength=len(L.LABELS) + 1)
    tail = histogram[::-1].cumsum()[::-1]
    return [float(tail[m] / total) for m in range(1, k + 1)]


def pair_survival(neg_masks: np.ndarray, g_masks: np.ndarray, k: int,
                  block: int = 2048) -> list[float]:
    """P(|fired_neg ∩ G| >= m) over every (negative, canary) pair."""
    histogram = np.zeros(len(L.LABELS) + 1, dtype=np.int64)
    for start in range(0, len(neg_masks), block):
        counts = np.bitwise_count(neg_masks[start : start + block, None] & g_masks[None, :])
        histogram += np.bincount(counts.ravel(), minlength=len(L.LABELS) + 1)
    tail = histogram[::-1].cumsum()[::-1]
    total = len(neg_masks) * len(g_masks)
    return [float(tail[m] / total) for m in range(1, k + 1)]


def rates(pos_fired: np.ndarray, g_masks: np.ndarray, neg_fired: np.ndarray,
          k: int) -> dict:
    n_pos, n_neg = len(pos_fired), len(neg_fired)
    tpr_def = survival(np.bitwise_count(pos_fired & g_masks), k, n_pos)
    tpr_att = survival(np.bitwise_count(pos_fired), k, n_pos)
    fpr_att = survival(np.bitwise_count(neg_fired), k, n_neg)
    fpr_def = pair_survival(neg_fired, g_masks, k)

    by_m = {}
    for i, m in enumerate(range(1, k + 1)):
        # fired ∩ G ⊆ fired, so a violation means the masking is wrong.
        assert tpr_att[i] >= tpr_def[i] - 1e-9, f"m={m}: TPR_att < TPR_def"
        assert fpr_att[i] >= fpr_def[i] - 1e-9, f"m={m}: FPR_att < FPR_def"
        by_m[m] = {
            "tpr_defender": round(tpr_def[i], 6),
            "fpr_defender": round(fpr_def[i], 6),
            "tpr_attacker": round(tpr_att[i], 6),
            "fpr_attacker": round(fpr_att[i], 6),
        }
    return by_m


def emit(out_dir: Path, k: int, by_m: dict, meta: dict) -> None:
    result = {"k": k, "by_m": by_m, **meta}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"k{k}.json").write_text(json.dumps(result, indent=2))
    print(f"\nk={k}  n_pos={meta['n_pos']}  n_neg={meta['n_neg_used']}")
    print(f"  {'m':>3}  {'TPR def':>8}  {'FPR def':>8}  {'TPR att':>8}  {'FPR att':>8}")
    for m, row in by_m.items():
        print(f"  {m:>3}  {row['tpr_defender']:>8.4f}  {row['fpr_defender']:>8.4f}  "
              f"{row['tpr_attacker']:>8.4f}  {row['fpr_attacker']:>8.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pos-scores", required=True, type=Path, nargs="+",
                    help="prefixes of the positive .npy/.ids.json pairs")
    ap.add_argument("--pos-source", required=True, type=Path, nargs="+",
                    help="the k_semantics.json files, in the same order")
    ap.add_argument("--neg-scores", required=True, type=Path)
    ap.add_argument("--gt-field", default="semantics",
                    choices=["semantics", "semantics_original"])
    ap.add_argument("--bin-by", default="verified", choices=["verified", "file"])
    ap.add_argument("--min-docs", type=int, default=50,
                    help="skip verified-count buckets thinner than this")
    ap.add_argument("--fpr-target", type=float, default=0.01)
    ap.add_argument("--condition", default="clean")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    if len(args.pos_scores) != len(args.pos_source):
        raise SystemExit("[fatal] --pos-scores and --pos-source must pair up")

    thr = np.array(L.thresholds(args.fpr_target), dtype=np.float32)

    # Negatives: one pool, shared by every panel. Positives are rewrites of
    # corpus documents and share the id space, so drop their sources.
    neg_scores, neg_ids = load_scores(args.neg_scores)
    overlap = set()
    for path in args.pos_source:
        overlap |= {r["id"] for r in json.loads(path.read_text())}
    keep = np.array([i not in overlap for i in neg_ids])
    n_dropped = int((~keep).sum())
    neg_fired = pack(neg_scores[keep] >= thr[None, :])
    print(f"negatives: {len(neg_fired)} kept, {n_dropped} dropped as positive sources")
    print(f"labels fired per negative: {np.bitwise_count(neg_fired).mean():.2f}")

    # Positives: gather (fired mask, G mask) per document across all files.
    fired_all, g_all, file_of = [], [], []
    for prefix, source in zip(args.pos_scores, args.pos_source):
        scores, ids = load_scores(prefix)
        by_id = {r["id"]: r for r in json.loads(source.read_text())}
        fired_all.append(pack(scores >= thr[None, :]))
        g_all.append(np.array(L.masks([by_id[i][args.gt_field] for i in ids]),
                              dtype=np.uint32))
        file_of.extend([int(re.match(r"(\d+)_", source.name).group(1))] * len(ids))

    pos_fired = np.concatenate(fired_all)
    g_masks = np.concatenate(g_all)
    file_k = np.array(file_of)
    verified_k = np.bitwise_count(g_masks)

    meta = {
        "condition": args.condition,
        "gt_field": args.gt_field,
        "bin_by": args.bin_by,
        "fpr_target": args.fpr_target,
        "n_neg_used": len(neg_fired),
        "n_neg_dropped_overlap": n_dropped,
        "mean_labels_fired_neg": float(np.bitwise_count(neg_fired).mean()),
    }

    if args.bin_by == "file":
        groups = [(k, file_k == k) for k in sorted(set(file_of))]
    else:
        counts = collections.Counter(verified_k.tolist())
        groups = [(k, verified_k == k) for k in sorted(counts)
                  if k >= 1 and counts[k] >= args.min_docs]
        skipped = {k: n for k, n in sorted(counts.items())
                   if k >= 1 and n < args.min_docs}
        if skipped:
            print(f"skipped thin buckets (< {args.min_docs} docs): {skipped}")
        print(f"documents with no verified canary, excluded: {counts.get(0, 0)}")

    for k, mask in groups:
        by_m = rates(pos_fired[mask], g_masks[mask], neg_fired, k)
        emit(args.out_dir, k, by_m, {
            **meta,
            "n_pos": int(mask.sum()),
            "mean_verified_canaries": float(verified_k[mask].mean()),
            "mean_labels_fired_pos": float(np.bitwise_count(pos_fired[mask]).mean()),
        })

    print(f"\nwrote {len(groups)} panels to {args.out_dir}")


if __name__ == "__main__":
    main()
