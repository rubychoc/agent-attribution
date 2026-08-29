"""
Remove corpus chunk records whose HTML content overlaps with the training data.

Usage:
    python remove_corpus_overlap.py

Reads:
    CORPUS_DIR    = $TOPICAL_CORPUS_DIR      (see paths.py)
    TRAINING_DATA = $TOPICAL_DATA_DIR/modernBERT_training_data_topical/formatted_bert_data.json

For each chunk_*.jsonl, rewrites it in-place keeping only records whose html
is NOT present in the training set. Originals are backed up as chunk_*.jsonl.bak
before modification.

Comparison: exact HTML string match via SHA-256 hash set.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path

import paths

CORPUS_DIR = paths.CORPUS_DIR
TRAINING_DATA = paths.TRAIN_DIR / 'formatted_bert_data.json'


def html_hash(html: str) -> str:
    return hashlib.sha256(html.encode('utf-8')).hexdigest()


def load_training_hashes(path: Path) -> set:
    print(f'Loading training data from {path} ...')
    with open(path) as f:
        records = json.load(f)
    hashes = {html_hash(r['html']) for r in records if 'html' in r}
    print(f'  {len(hashes)} unique HTML hashes in training set')
    return hashes


def process_chunk(chunk_path: Path, training_hashes: set) -> tuple[int, int]:
    """Rewrite chunk in-place, removing training-overlap records. Returns (kept, removed)."""
    kept = []
    removed = 0

    with open(chunk_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            h = html_hash(rec.get('html', ''))
            if h in training_hashes:
                removed += 1
            else:
                kept.append(line)

    if removed == 0:
        return len(kept), 0

    # Back up original before overwriting
    backup = chunk_path.with_suffix('.jsonl.bak')
    shutil.copy2(chunk_path, backup)

    with open(chunk_path, 'w') as f:
        for line in kept:
            f.write(line + '\n')

    return len(kept), removed


def main():
    training_hashes = load_training_hashes(TRAINING_DATA)

    print(f'Corpus directory: {CORPUS_DIR}')
    if not CORPUS_DIR.exists():
        print(f'ERROR: directory does not exist: {CORPUS_DIR}')
        return
    if not CORPUS_DIR.is_dir():
        print(f'ERROR: path is not a directory: {CORPUS_DIR}')
        return
    print(f'  Directory is accessible.')

    chunk_files = sorted(CORPUS_DIR.glob('chunk_*.jsonl'))
    if not chunk_files:
        print(f'No chunk files found in {CORPUS_DIR}')
        return

    print(f'Found {len(chunk_files)} chunk file(s) in {CORPUS_DIR}')

    total_kept = 0
    total_removed = 0

    for chunk_path in chunk_files:
        kept, removed = process_chunk(chunk_path, training_hashes)
        total_kept += kept
        total_removed += removed
        status = f'  {chunk_path.name}: kept {kept}, removed {removed}'
        if removed > 0:
            status += f'  [backup saved as {chunk_path.name}.bak]'
        print(status)

    print(f'\nDone. Total kept: {total_kept}, total removed: {total_removed}')


if __name__ == '__main__':
    main()
