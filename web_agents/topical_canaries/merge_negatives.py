#!/usr/bin/env python3
"""Concatenate the per-shard negative score files into one pair.

    merge_negatives.py --scores scores/ --out scores/neg
"""
import argparse
import json
from pathlib import Path

import numpy as np

import labels as L


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    shards = sorted(args.scores.glob("neg.[0-9]*.npy"),
                    key=lambda p: int(p.name.split(".")[1]))
    if not shards:
        raise SystemExit(f"no neg.<i>.npy shards under {args.scores}")

    arrays, ids = [], []
    for shard in shards:
        arrays.append(np.load(shard))
        prefix = shard.with_name(shard.name[: -len(".npy")])
        ids.extend(json.loads(L.with_ext(prefix, ".ids.json").read_text()))
        print(f"  {shard.name}  {arrays[-1].shape[0]} docs")

    scores = np.concatenate(arrays)
    if len(ids) != len(scores):
        raise SystemExit(f"{len(scores)} scores vs {len(ids)} ids")
    duplicates = len(ids) - len(set(ids))
    if duplicates:
        raise SystemExit(f"{duplicates} duplicate ids across shards")

    np.save(L.with_ext(args.out, ".npy"), scores)
    L.with_ext(args.out, ".ids.json").write_text(json.dumps(ids))
    print(f"merged {len(shards)} shards -> {args.out}.npy  {scores.shape}")


if __name__ == "__main__":
    main()
