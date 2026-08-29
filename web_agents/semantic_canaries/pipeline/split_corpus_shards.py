#!/usr/bin/env python3
"""
split_corpus_shards.py — split the giant corpus_merged.json array into N disjoint
shard files WITHOUT loading the whole ~13 GB array into RAM.

The corpus is one big JSON array of {"id": ..., "html": ...} records. We stream it
element-by-element and round-robin each record into shard (index % num_shards).
Round-robin (not contiguous blocks) keeps every shard about the same size even if
long docs cluster together, so the 6 GPUs finish at roughly the same time.

Each output shard is a valid JSON array with the SAME record shape as the input,
so eval_modernbert_chunks.py reads it unchanged.

Streaming: uses ijson if available (C-backed, robust); otherwise falls back to a
self-contained raw_decode scanner so no new dependency is required.

Usage:
    python split_corpus_shards.py \
        --input   /.../modernBERT_testing_data_topical/corpus_merged.json \
        --out_dir /.../modernBERT_testing_data_topical/shards \
        --num_shards 6
"""
import argparse
import io
import json
from pathlib import Path


def _iter_records_ijson(fh):
    import ijson
    yield from ijson.items(fh, "item")


def _iter_records_fallback(fh, bufsize=8 << 20):
    """Stream top-level objects from a JSON array using json.raw_decode.

    Keeps only one record's worth of text (plus the read buffer) in memory.
    """
    dec = json.JSONDecoder()
    buf = ""
    pos = 0
    started = False
    eof = False

    def refill():
        nonlocal buf, pos, eof
        if pos > 0:
            buf = buf[pos:]
            pos = 0
        chunk = fh.read(bufsize)
        if not chunk:
            eof = True
            return False
        buf += chunk
        return True

    refill()
    while True:
        while pos < len(buf) and buf[pos] in " \t\r\n,":
            pos += 1
        if not started:
            if pos < len(buf) and buf[pos] == "[":
                pos += 1
                started = True
                continue
            if not refill() and eof:
                return
            continue
        if pos < len(buf) and buf[pos] == "]":
            return
        if pos >= len(buf):
            if not refill():
                return
            continue
        try:
            obj, end = dec.raw_decode(buf, pos)
        except json.JSONDecodeError:
            if not refill() and eof:
                raise
            continue
        pos = end
        yield obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_shards", type=int, default=6)
    ap.add_argument("--report_every", type=int, default=50000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [out_dir / f"corpus_shard_{i}.json" for i in range(args.num_shards)]
    writers = [open(p, "w", encoding="utf-8") for p in paths]
    counts = [0] * args.num_shards
    for w in writers:
        w.write("[")

    total = 0
    with open(args.input, "rb") as raw:
        try:
            import ijson  # noqa: F401
            rec_iter = _iter_records_ijson(raw)
        except ImportError:
            rec_iter = _iter_records_fallback(io.TextIOWrapper(raw, encoding="utf-8"))

        for rec in rec_iter:
            s = total % args.num_shards
            w = writers[s]
            if counts[s]:
                w.write(",")
            json.dump(rec, w, ensure_ascii=False)
            counts[s] += 1
            total += 1
            if total % args.report_every == 0:
                print(f"  ... {total:,} records", flush=True)

    for w in writers:
        w.write("]")
        w.close()

    print(f"\nDone. {total:,} records split into {args.num_shards} shards:")
    for p, c in zip(paths, counts):
        print(f"  {p}  ({c:,} records)")


if __name__ == "__main__":
    main()
