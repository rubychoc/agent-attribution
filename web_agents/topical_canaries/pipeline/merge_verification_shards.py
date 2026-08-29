#!/usr/bin/env python3
"""
merge_verification_shards.py — combine verify_labels.py --shard-tag outputs into
the single canonical files, once every shard (the default untagged run included)
has fully finished.

Each shard runs disjoint --stems, so per-stem labeled_verified/{stem}_labeled.json
files never collide and need no merging — this script is only for the three
run-wide accounting files verify_labels.py isolates per shard so concurrent
shards never clobber each other's writes:

  verification_cache.json / verification_cache.<tag>.json
      content-addressed (md5(chunk+semantic)) model-verdict cache -> dict union.
  verification_disagreements.json / verification_disagreements.<tag>.json
      one row per judge/verified mismatch -> list concat, deduped by
      (id, stem, semantic) in case a stem was ever raced by two shards.
  verification_summary.json / verification_summary.<tag>.json
      per-semantic + calibration counts -> summed (additive by construction:
      every stem contributes to exactly one shard), rates recomputed from the
      summed counts so the merged file is defined identically to what a single
      whole-corpus run would have produced. elapsed_sec is the MAX across shards
      (shards ran in parallel, so summing would misrepresent wall time).

Run this AFTER every shard process (tagged and untagged) has exited — merging
mid-run just gets overwritten by that shard's next checkpoint.

Usage:
    python merge_verification_shards.py --data-dir DIR
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path


def _load(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def merge_cache(data_dir: Path) -> None:
    files = sorted(data_dir.glob("verification_cache*.json"))
    merged: dict = {}
    conflicts = 0
    for p in files:
        for k, v in _load(p).items():
            if k in merged and merged[k] != v:
                conflicts += 1
            merged[k] = v
    out = data_dir / "verification_cache.json"
    _save(out, merged)
    print(f"[cache]         {len(files)} files -> {len(merged)} entries "
          f"({conflicts} key conflicts) -> {out}")


def merge_disagreements(data_dir: Path) -> list[dict]:
    files = sorted(data_dir.glob("verification_disagreements*.json"))
    seen: set = set()
    merged: list = []
    dups = 0
    for p in files:
        for row in _load(p):
            key = (row["id"], row["stem"], row["semantic"])
            if key in seen:
                dups += 1
                continue
            seen.add(key)
            merged.append(row)
    out = data_dir / "verification_disagreements.json"
    _save(out, merged)
    print(f"[disagreements] {len(files)} files -> {len(merged)} rows ({dups} dupes dropped) -> {out}")
    return merged


PER_SEM_KEYS = ("total", "agree", "flip_1to0", "flip_0to1",
                "decided_by_signature", "decided_by_model", "unverifiable_present")


def merge_summary(data_dir: Path, disagreements_count: int) -> None:
    files = sorted(data_dir.glob("verification_summary*.json"))
    per_sem: dict[str, dict[str, int]] = defaultdict(lambda: {k: 0 for k in PER_SEM_KEYS})
    cal = {"landed_seed_total": 0, "landed_seed_kept": 0, "neg_train_pairs": 0, "neg_train_pred_pos": 0}
    elapsed_max = 0.0

    for p in files:
        s = _load(p)
        elapsed_max = max(elapsed_max, s.get("totals", {}).get("elapsed_sec", 0.0))
        for sem, d in s.get("per_semantic", {}).items():
            acc = per_sem[sem]
            for k in PER_SEM_KEYS:
                acc[k] += d.get(k, 0)
        c = s.get("calibration", {})
        for k in cal:
            cal[k] += c.get(k) or 0

    final_per_sem = {}
    tot = {"total": 0, "agree": 0, "flip_1to0": 0, "flip_0to1": 0}
    for sem, c in sorted(per_sem.items()):
        n = c["total"] or 1
        final_per_sem[sem] = {
            "total": c["total"], "agree": c["agree"], "agree_rate": round(c["agree"] / n, 4),
            "flip_1to0": c["flip_1to0"], "flip_0to1": c["flip_0to1"],
            "decided_by_signature": c["decided_by_signature"], "decided_by_model": c["decided_by_model"],
            "unverifiable_present": c["unverifiable_present"],
        }
        for k in tot:
            tot[k] += c[k]

    calibration = {
        "landed_seed_total": cal["landed_seed_total"],
        "landed_seed_kept": cal["landed_seed_kept"],
        "landed_seed_recall": round(cal["landed_seed_kept"] / cal["landed_seed_total"], 4)
        if cal["landed_seed_total"] else None,
        "neg_train_pairs": cal["neg_train_pairs"],
        "neg_train_pred_pos": cal["neg_train_pred_pos"],
        "neg_train_positive_rate": round(cal["neg_train_pred_pos"] / cal["neg_train_pairs"], 4)
        if cal["neg_train_pairs"] else None,
    }
    summary = {
        "totals": {
            "pairs": tot["total"], "agree": tot["agree"],
            "agree_rate": round(tot["agree"] / (tot["total"] or 1), 4),
            "flip_1to0": tot["flip_1to0"], "flip_0to1": tot["flip_0to1"],
            "disagreements": disagreements_count,
            "elapsed_sec": round(elapsed_max, 1),
        },
        "calibration": calibration,
        "per_semantic": final_per_sem,
    }
    out = data_dir / "verification_summary.json"
    _save(out, summary)
    print(f"[summary]       {len(files)} files -> {out}")

    t = summary["totals"]
    print(f"\npairs checked : {t['pairs']:,}")
    print(f"agreement     : {t['agree_rate']:.1%}  ({t['agree']:,})")
    print(f"flips 1 -> 0  : {t['flip_1to0']:,}")
    print(f"flips 0 -> 1  : {t['flip_0to1']:,}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge verify_labels.py --shard-tag outputs.")
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    if not list(data_dir.glob("verification_cache*.json")):
        print(f"No verification_cache*.json files found under {data_dir}", file=sys.stderr)
        sys.exit(1)

    merge_cache(data_dir)
    disagreements = merge_disagreements(data_dir)
    merge_summary(data_dir, len(disagreements))


if __name__ == "__main__":
    main()
