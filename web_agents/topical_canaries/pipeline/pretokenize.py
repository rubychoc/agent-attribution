"""
pretokenize.py

Tokenize every source document's HTML once into a shared on-disk cache that
verify_labels.py can reuse, so the large HTML is never re-tokenized for each of a
document's 28 questions. CPU-only and safe to run alongside a live verify run:
writes are atomic (tmp + rename) and existing entries are skipped, so the two
processes cooperatively fill the same cache.

The full, unmodified HTML is tokenized — nothing is stripped. Output:

    <data-dir>/token_cache/<md5(html)>.npy   int32 array of token ids

Usage
-----
    python pretokenize.py --model /mnt/.../gemma-4-31B-it          # whole corpus
    python pretokenize.py --model ... --stems 3_semantics,5_semantics
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_labels as V  # noqa: E402  (reuse discover_stems / get_html / paths)


doc_token_key = V.doc_token_key  # single source of truth, shared with verify_labels


def run(args) -> None:
    data_dir = Path(args.data_dir)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    cache = data_dir / "token_cache"
    cache.mkdir(exist_ok=True)

    only = set(args.stems.split(",")) if args.stems else None
    stems = V.discover_stems(data_dir, only)
    if not stems:
        print("No matching stems found.", file=sys.stderr)
        return

    # Collect unique documents across every stem (the same source id is reused
    # across k-files, and identical HTML shares one cache entry).
    seen: set[str] = set()
    todo: list[tuple[str, str]] = []
    for _stem, src_path, _lab in stems:
        with open(src_path, encoding="utf-8") as f:
            for r in json.load(f):
                html = V.get_html(r)
                if not html:
                    continue
                k = doc_token_key(html)
                if k in seen:
                    continue
                seen.add(k)
                if not (cache / f"{k}.npy").exists():
                    todo.append((k, html))

    print(f"{len(seen)} unique docs; {len(todo)} still to tokenize -> {cache}")
    t0 = time.time()
    done = 0
    for k, html in todo:
        # Re-check existence each time: a concurrent verify run may have written it.
        path = cache / f"{k}.npy"
        if path.exists():
            continue
        ids = tok.encode(html, add_special_tokens=False)
        tmp = cache / f"{k}.{os.getpid()}.tmp.npy"
        np.save(tmp, np.asarray(ids, dtype=np.int32))
        tmp.replace(path)  # atomic: readers never see a partial file
        done += 1
        if done % 500 == 0:
            rate = done / max(1e-9, time.time() - t0)
            print(f"  {done}/{len(todo)}  ({time.time() - t0:.0f}s, {rate:.0f} docs/s)")

    print(f"done: tokenized {done} docs in {time.time() - t0:.0f}s "
          f"({len(seen)} total cached in {cache})")


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-tokenize document HTML into a shared cache.")
    p.add_argument("--data-dir", default=str(V.DEFAULT_DATA_DIR))
    p.add_argument("--model", default=V.DEFAULT_MODEL, help="Tokenizer source (same model as verify).")
    p.add_argument("--stems", default=None, help="Comma-separated stems (default: all).")
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
