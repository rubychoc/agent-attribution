#!/usr/bin/env python3
"""
Pre-chunk formatted_bert_data.json into per-record token chunks for MIL training.

Each formatted record (one doc + its 28-dim label/mask vectors) is tokenized once
and split into the *fewest evenly-sized* <= max_length token windows:

    N    = ceil(T / max_length)            # fewest windows that cover the doc
    size = ceil(T / N)                     # evened-out chunk size (no starved tail)

so an <=8192-token doc becomes a single chunk (identical to the non-MIL setup) and
a ~20k-token doc becomes 3 balanced ~6.7k chunks. Nothing is truncated.

INCREMENTAL BY DESIGN
---------------------
The chunker is keyed on a content hash of (html + labels + masks), which is unique
per record even though doc_id is reused across semantics. Each record is written to
its own shard file  chunked/<hash>.pt  so:

  * re-running only tokenizes records whose (html, labels, masks) changed or are new;
  * shards whose hash is no longer present in the source are pruned (unless
    --no-prune), so an updated formatted_bert_data.json stays in sync without a
    full re-chunk.

A manifest (chunked/manifest.json) records, per shard, the doc_id / multilabel /
n_chunks / token count so the training Dataset can load the bag list without
re-reading every shard, and so we can diff against the source cheaply.

Usage:
    python chunk_bert_dataset.py                      # topical data, default paths
    python chunk_bert_dataset.py --max_length 8192 --workers 8
    python chunk_bert_dataset.py --no-prune           # keep orphaned shards
"""

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import paths

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# Paths — mirror build_bert_dataset.py so the active label space stays topical.
# ---------------------------------------------------------------------------
_SCRIPT_DIR   = Path(__file__).resolve().parent                     # web_agents/semantic_canaries/
_DATASETS_DIR = paths.DATA_DIR
_DEFAULT_DATA_DIR = Path(
    os.environ.get("BERT_DATA_DIR", _DATASETS_DIR / "modernBERT_training_data_topical")
)
_DEFAULT_INPUT   = _DEFAULT_DATA_DIR / "formatted_bert_data.json"
_DEFAULT_OUT_DIR = _DEFAULT_DATA_DIR / "chunked"

MODEL_NAME = "answerdotai/ModernBERT-base"

# A tokenizer per worker process (built lazily so it isn't pickled across procs).
_TOKENIZER = None


def _get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _TOKENIZER


# ---------------------------------------------------------------------------
# Content hash — unique per record (doc_id is NOT unique; html is reused across
# semantics, so we fold the supervision vectors in too). Masks are part of the
# key because a record can differ by mask alone: an injected-but-undetected
# position keeps label=1 and only flips mask 1 -> 0, so hashing labels alone
# would let a re-labelled corpus silently reuse the previous shards.
# ---------------------------------------------------------------------------
def record_hash(rec: dict) -> str:
    h = hashlib.sha1()
    h.update(rec.get("html", "").encode("utf-8", "ignore"))
    h.update(json.dumps(rec.get("labels", []), separators=(",", ":")).encode())
    h.update(json.dumps(rec.get("masks", []), separators=(",", ":")).encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Chunking: fewest evenly-sized <= max_length windows over the token ids.
# ---------------------------------------------------------------------------
def chunk_evenly(token_ids: list[int], max_length: int) -> list[list[int]]:
    T = len(token_ids)
    if T == 0:
        return [[]]
    N = max(1, math.ceil(T / max_length))
    size = math.ceil(T / N)
    return [token_ids[i:i + size] for i in range(0, T, size)]


def _process_record(args) -> dict:
    """Tokenize one record, chunk it, and write chunked/<hash>.pt. Returns manifest row."""
    rec, out_dir, max_length = args
    tok = _get_tokenizer()
    key = record_hash(rec)
    shard_path = os.path.join(out_dir, f"{key}.pt")

    # Tokenize the full document once, WITHOUT truncation or padding.
    # add_special_tokens=False so we can slice cleanly; special tokens are added
    # per-chunk at load time (or left to the collate) — see note in the trainer.
    enc = tok(rec["html"], truncation=False, add_special_tokens=True)
    ids = enc["input_ids"]

    chunks = chunk_evenly(ids, max_length)
    chunk_tensors = [torch.tensor(c, dtype=torch.long) for c in chunks]

    payload = {
        "doc_id": rec["doc_id"],
        "hash": key,
        "labels": torch.tensor(rec["labels"], dtype=torch.float32),
        "masks": torch.tensor(rec["masks"], dtype=torch.float32),
        "multilabel": int(rec.get("multilabel", 0)),
        "chunks": chunk_tensors,          # list of 1-D LongTensors, each <= max_length
    }
    torch.save(payload, shard_path)

    return {
        "hash": key,
        "doc_id": rec["doc_id"],
        "multilabel": int(rec.get("multilabel", 0)),
        "n_chunks": len(chunk_tensors),
        "n_tokens": len(ids),
    }


def main():
    ap = argparse.ArgumentParser(description="Incrementally chunk formatted_bert_data.json for MIL training")
    ap.add_argument("--input", default=str(_DEFAULT_INPUT))
    ap.add_argument("--out_dir", default=str(_DEFAULT_OUT_DIR))
    ap.add_argument("--max_length", type=int, default=8192,
                    help="Per-chunk token cap (ModernBERT context = 8192).")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-prune", action="store_true",
                    help="Keep shard files whose hash is no longer in the source.")
    ap.add_argument("--force", action="store_true",
                    help="Re-chunk every record even if its shard already exists.")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.json")

    print(f"Input      : {args.input}")
    print(f"Out dir    : {out_dir}")
    print(f"Max length : {args.max_length}")

    with open(args.input, encoding="utf-8") as f:
        records = json.load(f)
    print(f"Source records: {len(records)}")

    # Current set of hashes in the source.
    source_hashes = {record_hash(r): r for r in records}

    # Existing shards on disk (by hash) so we only chunk what's new/changed.
    existing = {
        p.stem for p in Path(out_dir).glob("*.pt")
    }

    if args.force:
        todo = list(records)
    else:
        todo = [r for h, r in source_hashes.items() if h not in existing]

    print(f"Already chunked : {len(existing)} shards on disk")
    print(f"To (re)chunk    : {len(todo)} records")

    # ---- chunk the new/changed records ----
    new_rows = []
    if todo:
        work = [(r, out_dir, args.max_length) for r in todo]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for row in tqdm(ex.map(_process_record, work), total=len(work), desc="Chunking"):
                    new_rows.append(row)
        else:
            for w in tqdm(work, desc="Chunking"):
                new_rows.append(_process_record(w))

    # ---- prune orphaned shards (hash no longer in source) ----
    pruned = 0
    if not args.no_prune:
        orphans = existing - set(source_hashes.keys())
        for h in orphans:
            try:
                os.remove(os.path.join(out_dir, f"{h}.pt"))
                pruned += 1
            except OSError as e:
                print(f"  [WARN] could not remove orphan {h}: {e}", file=sys.stderr)

    # ---- rebuild the manifest from what's now on disk (source order) ----
    # Load prior manifest rows so untouched shards keep their metadata without
    # re-reading every .pt file.
    prior = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, encoding="utf-8") as f:
                for row in json.load(f).get("shards", []):
                    prior[row["hash"]] = row
        except (json.JSONDecodeError, KeyError):
            prior = {}
    for row in new_rows:
        prior[row["hash"]] = row

    manifest_rows = []
    for h in source_hashes:                       # preserve source ordering
        row = prior.get(h)
        if row is None:
            # Shard exists but we have no metadata row (e.g. first run after an
            # interrupted chunking) — read it back once to recover the counts.
            sp = os.path.join(out_dir, f"{h}.pt")
            if os.path.isfile(sp):
                payload = torch.load(sp, map_location="cpu", weights_only=False)
                row = {
                    "hash": h,
                    "doc_id": payload["doc_id"],
                    "multilabel": payload["multilabel"],
                    "n_chunks": len(payload["chunks"]),
                    "n_tokens": int(sum(len(c) for c in payload["chunks"])),
                }
            else:
                continue
        manifest_rows.append(row)

    manifest = {
        "max_length": args.max_length,
        "model_name": MODEL_NAME,
        "n_records": len(manifest_rows),
        "shards": manifest_rows,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    # ---- summary ----
    total_chunks = sum(r["n_chunks"] for r in manifest_rows)
    multi_chunk = sum(1 for r in manifest_rows if r["n_chunks"] > 1)
    print()
    print(f"Chunked (new/changed) : {len(new_rows)}")
    print(f"Pruned (orphaned)     : {pruned}")
    print(f"Manifest records      : {len(manifest_rows)}")
    print(f"Total chunks          : {total_chunks}  (avg {total_chunks/max(1,len(manifest_rows)):.2f}/doc)")
    print(f"Docs needing >1 chunk : {multi_chunk} ({100*multi_chunk/max(1,len(manifest_rows)):.1f}%)")
    print(f"Manifest written to   : {manifest_path}")


if __name__ == "__main__":
    main()
