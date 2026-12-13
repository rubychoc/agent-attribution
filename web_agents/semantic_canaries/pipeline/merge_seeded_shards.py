#!/usr/bin/env python
"""
merge_seeded_shards.py

Assemble the final verified test set from the per-shard partials written by
verify_seeded_labels.py, and build the reports from those outputs directly.

For each stem the merged file preserves the SOURCE file's document order and every
original field (id, html, ...). Only ``semantics`` changes — it is the seeded list
minus whatever gemma confidently could not find — and a ``semantics_original``
field is added so the original seed is never lost. Documents whose whole seed list
was rejected stay in place with ``"semantics": []``.

Note this means a file named ``3_semantics.json`` no longer guarantees k=3 per
document: k is now per-document (``len(row["semantics"])``), while the FILENAME
still records the number of semantics that were originally injected.

Reports (regenerated from the merged outputs, never from shard-tagged state — a
reused --shard-tag can clobber tag-scoped accounting files, but the partials and
merged files themselves are always correct):

  verification_removals.json   every removed (doc, semantic) with source + evidence
  verification_summary.json    per-stem and per-semantic keep/remove counts

Usage
-----
  python merge_seeded_shards.py                     # default source + out dirs
  python merge_seeded_shards.py --require-complete  # fail unless every doc is covered
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import paths

BASE_DIR = paths.WEB_AGENTS_DIR
DEFAULT_DATA_DIR = paths.TEST_DIR
DEFAULT_OUT_DIR = BASE_DIR / "datasets" / "modernBERT_testing_data_topical_verified"
EXCLUDED_STEMS = {"corpus_merged"}


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge verify_seeded_labels.py shard partials.")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--require-complete", action="store_true",
                    help="Exit non-zero if any source document has no shard verdict.")
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    partial_dir = out_dir / "_verify_work" / "partial"
    if not partial_dir.exists():
        raise SystemExit(f"No partials found at {partial_dir}")

    removals: list[dict] = []
    per_stem: dict[str, dict] = {}
    per_sem: dict[str, dict[str, int]] = defaultdict(lambda: {"kept": 0, "removed": 0})
    src_counts: dict[str, int] = defaultdict(int)
    missing_total = 0

    for src_path in sorted(data_dir.glob("*_semantics.json")):
        stem = src_path.stem
        if stem in EXCLUDED_STEMS:
            continue
        with open(src_path, encoding="utf-8") as f:
            src_rows = json.load(f)

        # Collect every shard's verdicts for this stem. Shards own disjoint documents,
        # so a later file can never contradict an earlier one; last write wins harmlessly.
        verdicts: dict[str, dict] = {}
        shard_files = sorted(partial_dir.glob(f"{stem}.*.json"))
        for pf in shard_files:
            with open(pf, encoding="utf-8") as f:
                for r in json.load(f):
                    verdicts[r["id"]] = r

        merged, missing = [], []
        for row in src_rows:
            doc_id = row.get("id")
            seed = list(row.get("semantics") or [])
            v = verdicts.get(doc_id)
            out_row = dict(row)
            if v is None:
                missing.append(doc_id)
                out_row["semantics"] = seed          # unverified -> untouched seed
            else:
                out_row["semantics"] = list(v["semantics"])
                for s, d in (v.get("decisions") or {}).items():
                    if d.get("keep"):
                        per_sem[s]["kept"] += 1
                    else:
                        per_sem[s]["removed"] += 1
                        removals.append({"id": doc_id, "stem": stem, "semantic": s,
                                         "source": d.get("source"), "evidence": d.get("evidence", "")})
            out_row["semantics_original"] = seed
            merged.append(out_row)
            src_counts[stem] += 1

        save_json(out_dir / f"{stem}.json", merged)
        n_seed = sum(len(r["semantics_original"]) for r in merged)
        n_kept = sum(len(r["semantics"]) for r in merged)
        per_stem[stem] = {
            "docs": len(merged),
            "docs_unverified": len(missing),
            "shard_files": len(shard_files),
            "seeded_semantics": n_seed,
            "kept": n_kept,
            "removed": n_seed - n_kept,
            "removal_rate": round((n_seed - n_kept) / max(1, n_seed), 4),
            "mean_k_before": round(n_seed / max(1, len(merged)), 3),
            "mean_k_after": round(n_kept / max(1, len(merged)), 3),
            "docs_emptied": sum(1 for r in merged if not r["semantics"]),
        }
        missing_total += len(missing)
        print(f"[{stem}] {len(merged)} docs  seeds {n_seed} -> {n_kept} "
              f"({per_stem[stem]['removal_rate'] * 100:.1f}% removed, "
              f"k {per_stem[stem]['mean_k_before']} -> {per_stem[stem]['mean_k_after']}"
              + (f", {len(missing)} UNVERIFIED" if missing else "") + ")")

    tot_seed = sum(v["seeded_semantics"] for v in per_stem.values())
    tot_removed = sum(v["removed"] for v in per_stem.values())
    summary = {
        "docs": sum(v["docs"] for v in per_stem.values()),
        "docs_unverified": missing_total,
        "seeded_semantics": tot_seed,
        "removed": tot_removed,
        "removal_rate": round(tot_removed / max(1, tot_seed), 4),
        "removals_by_source": dict(sorted(
            ((k, sum(1 for r in removals if r["source"] == k))
             for k in {r["source"] for r in removals}), key=lambda kv: -kv[1])),
        "per_stem": per_stem,
        "per_semantic": {s: {**c, "removal_rate": round(c["removed"] / max(1, c["kept"] + c["removed"]), 4)}
                         for s, c in sorted(per_sem.items(),
                                            key=lambda kv: -kv[1]["removed"] / max(1, sum(kv[1].values())))},
    }
    save_json(out_dir / "verification_removals.json", removals)
    save_json(out_dir / "verification_summary.json", summary)

    print(f"\nTOTAL: {summary['docs']} docs, {tot_seed} seeded semantics, "
          f"{tot_removed} removed ({summary['removal_rate'] * 100:.1f}%), "
          f"{missing_total} docs unverified")
    print(f"Wrote {len(per_stem)} verified stem files + verification_removals.json + "
          f"verification_summary.json under {out_dir}")

    if args.require_complete and missing_total:
        raise SystemExit(f"{missing_total} documents had no shard verdict — rerun the missing shards.")


if __name__ == "__main__":
    main()
