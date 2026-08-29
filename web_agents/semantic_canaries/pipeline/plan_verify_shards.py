#!/usr/bin/env python3
"""
plan_verify_shards.py — split the NOT-YET-VERIFIED stems of verify_labels.py's
--data-dir into N doc-count-balanced groups, one per GPU shard.

A stem is "not yet verified" if labeled_verified/{stem}_labeled.json does not
exist yet. Any stem an already-running unsharded verify_labels.py process is
currently mid-way through (it won't show as done until it finishes, since the
output file is written once, atomically, at the very end of that stem) should be
passed via --skip-stem so the new shards don't duplicate work on it; that process
will simply skip it itself once it reaches it, if by then a shard has finished it.

Docs-per-stem is used as the balancing weight (a cheap proxy for verification
cost — the real cost is docs x semantics-needing-a-second-opinion, which isn't
known ahead of time) via largest-first greedy bin-packing.

Usage:
    python plan_verify_shards.py --data-dir DIR --num-shards N [--skip-stem STEM ...]

Prints N lines of comma-separated stem lists, one per shard (for eval in bash:
mapfile -t GROUPS < <(python plan_verify_shards.py ...)), and a per-shard doc-count
summary to stderr.
"""
import argparse
import json
import sys
from pathlib import Path


def discover(data_dir: Path) -> list[tuple[str, int]]:
    """(stem, doc_count) for every stem with a labeled file, sorted by stem name —
    same source verify_labels.py's discover_stems() uses, so 'all stems' matches."""
    out = []
    for lab in sorted((data_dir / "labeled").glob("*_labeled.json")):
        stem = lab.name[: -len("_labeled.json")]
        src = data_dir / f"{stem}.json"
        if not src.exists():
            continue
        with open(src, encoding="utf-8") as f:
            n = len(json.load(f))
        out.append((stem, n))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--skip-stem", action="append", default=[],
                     help="Stem to exclude from the plan (e.g. one an existing unsharded run is "
                          "currently mid-way through). Repeatable.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    verified_dir = data_dir / "labeled_verified"
    skip = set(args.skip_stem)

    remaining = [
        (stem, n) for stem, n in discover(data_dir)
        if stem not in skip and not (verified_dir / f"{stem}_labeled.json").exists()
    ]
    if not remaining:
        print("No remaining stems to shard.", file=sys.stderr)
        sys.exit(1)

    remaining.sort(key=lambda t: -t[1])  # largest first
    groups: list[list[str]] = [[] for _ in range(args.num_shards)]
    totals = [0] * args.num_shards
    for stem, n in remaining:
        i = min(range(args.num_shards), key=lambda i: totals[i])
        groups[i].append(stem)
        totals[i] += n

    print(f"Planned {len(remaining)} stems ({sum(n for _, n in remaining)} docs) "
          f"across {args.num_shards} shards:", file=sys.stderr)
    for i, (g, t) in enumerate(zip(groups, totals)):
        print(f"  shard {i}: {len(g)} stems, {t} docs -> {','.join(g)}", file=sys.stderr)

    for g in groups:
        print(",".join(g))


if __name__ == "__main__":
    main()
