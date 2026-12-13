#!/usr/bin/env python3
"""
split_corpus.py — split one big JSON-array corpus into N disjoint shard files,
in a single streaming pass so we never hold the whole 13 GB array in RAM.

The corpus is a top-level JSON array of flat records:  [ {"id": ..., "html": ...}, ... ]
We assign record k to shard (k % N) — round-robin, so every shard is roughly the
same size and (because doc order in the corpus is not size-sorted) roughly the
same total work. Each shard is written as its own JSON array file, ready to feed
straight into eval_modernbert_chunks.py --input_file.

Streaming splits on the fixed record-start delimiter `{"id": "` (see _DELIM_RE):
records are the byte slices between consecutive delimiters, so we jump from one
record to the next with a C-level regex scan instead of visiting every byte of
the huge html values. Each slice is validated with json.loads before it is
emitted, so a malformed split can never reach the shard files. This works because
the corpus is a flat array of {id, html} objects; it is NOT a general JSON
streamer.

Usage:
    python split_corpus.py --input corpus_merged.json --out_dir shards/ --num_shards 6
    # -> shards/corpus_shard_0.json .. corpus_shard_5.json  (+ split_manifest.json)

Re-running is safe: it overwrites the shard files. It also writes a manifest with
per-shard counts so the launcher/merge can sanity-check nothing was lost.
"""

import argparse
import itertools
import json
import os
import re
from pathlib import Path

# Record-start delimiter. Every corpus record is {"id": "doc_NNNNNNN", ...}. This
# exact byte pattern cannot appear *inside* an html value, because there any '"'
# is JSON-escaped as \" — so a literal `{"id":` (unescaped quotes) only ever marks
# the real start of a record. We split on it and treat the bytes between two
# consecutive matches as one record. This lets us jump record-to-record with
# bytes.find (pure C, huge skips) instead of visiting every byte in Python.
_DELIM_RE = re.compile(rb'\{"id":\s*"')


def _iter_top_level_objects(path, read_size=64 << 20):
    """Yield each top-level array element as a raw JSON string.

    FAST PATH: locate record starts by the fixed `{"id": "` delimiter and slice
    between them, so we never char-scan the huge html values. Each candidate slice
    is trimmed of the trailing separator (the ', ' or ']' after the record's '}')
    and validated with json.loads — cheap next to the I/O, and it guarantees we
    never emit a malformed record even if the delimiter assumption were ever
    violated (json.loads would raise and we'd know immediately rather than writing
    corrupt shards).

    We read in large chunks and keep an unconsumed tail so a record straddling a
    chunk boundary is completed on the next read. The tail from the last emitted
    record's end onward is carried forward; we only emit a record once we've seen
    the NEXT delimiter (or EOF), which proves the current record is complete.
    """
    def _emit(raw_bytes):
        # raw_bytes runs from one record's '{' up to (but not including) the next
        # record's '{' — so it ends with the record's '}' plus the ', ' separator
        # or the final ']'/whitespace. Trim back to the last '}' and validate.
        rec = raw_bytes[: raw_bytes.rfind(b"}") + 1]
        json.loads(rec)     # correctness guard; raises on any malformed slice
        return rec.decode("utf-8")

    buf = b""              # holds the current (possibly partial) record onward
    with open(path, "rb") as f:
        while True:
            data = f.read(read_size)
            if not data:
                break
            buf += data
            # Find all record starts currently in buf. The last one may be an
            # incomplete record (its bytes continue in the next read), so we keep
            # it in buf and only emit records that are fully delimited on both
            # sides (i.e. every match except the last).
            starts = [m.start() for m in _DELIM_RE.finditer(buf)]
            if len(starts) >= 2:
                for a, b in zip(starts, starts[1:]):
                    yield _emit(buf[a:b])
                buf = buf[starts[-1]:]   # keep the last, still-open record

        # EOF: the tail holds the final record, ending at the corpus's closing ']'
        m = _DELIM_RE.search(buf)
        if m:
            yield _emit(buf[m.start():])



def _load_whole(path):
    """Fallback: parse the file with a plain json.load and return its records.

    The streaming fast path keys on the literal bytes `{"id": "`, which only appear
    when the file was written compactly. A file written with an indent (as
    merge_seeded_shards.py writes the verified k-files) starts records as
    `{\n    "id":` and the delimiter never matches -- yielding ZERO records and,
    downstream, an eval that "succeeds" over an empty corpus. Anything small enough
    to have been written with an indent is small enough to load whole.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise SystemExit(f"{path}: expected a top-level JSON array")
    return data

def main():
    ap = argparse.ArgumentParser(description="Split a JSON-array corpus into N shards (streaming).")
    ap.add_argument("--input", required=True, help="Path to the big JSON-array corpus.")
    ap.add_argument("--out_dir", required=True, help="Directory to write corpus_shard_*.json into.")
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument("--prefix", default="corpus_shard_",
                    help="Shard filename prefix (default corpus_shard_ -> corpus_shard_0.json ...).")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = [out_dir / f"{args.prefix}{i}.json" for i in range(args.num_shards)]
    files = [open(p, "w", encoding="utf-8") for p in shard_paths]
    counts = [0] * args.num_shards
    first = [True] * args.num_shards

    for f in files:
        f.write("[")

    # The streaming scan only finds records in a compactly-written file. Probe it
    # first; if it yields nothing, the file is almost certainly indented, so fall
    # back to a whole-file parse rather than silently writing empty shards.
    stream = _iter_top_level_objects(args.input)
    try:
        probe = next(stream)
        records = itertools.chain([probe], stream)
    except StopIteration:
        print("  streaming scan found no records (indented file?) - loading whole file")
        records = (json.dumps(r, ensure_ascii=False) for r in _load_whole(args.input))

    total = 0
    for k, raw in enumerate(records):
        s = k % args.num_shards
        f = files[s]
        if first[s]:
            first[s] = False
        else:
            f.write(",")
        f.write(raw)
        counts[s] += 1
        total += 1
        if total % 5000 == 0:
            print(f"  ... {total} records routed", flush=True)

    for f in files:
        f.write("]")
        f.close()

    if total == 0:
        raise SystemExit(f"{args.input}: split produced ZERO records - refusing to write empty shards")

    manifest = {
        "input": os.path.abspath(args.input),
        "num_shards": args.num_shards,
        "total_records": total,
        "shards": [
            {"index": i, "path": str(shard_paths[i].resolve()), "count": counts[i]}
            for i in range(args.num_shards)
        ],
    }
    manifest_path = out_dir / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone. {total} records -> {args.num_shards} shards")
    for i in range(args.num_shards):
        print(f"  shard {i}: {counts[i]:>8} records  -> {shard_paths[i]}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
