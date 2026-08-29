"""
Quick sanity check for the downloaded corpus.
Prints the number of chunk files found and one example record from each.
"""

import json
from pathlib import Path

import paths

CORPUS_DIR = paths.CORPUS_DIR

chunks = sorted(CORPUS_DIR.glob('chunk_*.jsonl'))
print(f'Found {len(chunks)} chunk file(s)\n')

total = 0
for chunk in chunks:
    with open(chunk) as f:
        lines = f.readlines()
    count = len(lines)
    total += count
    record = json.loads(lines[0])
    print(f'--- {chunk.name} ({count} records) ---')
    for k, v in record.items():
        display = str(v)
        if len(display) > 200:
            display = display[:200] + '...'
        print(f'  {k}: {display}')
    print()

print(f'Total records across all chunks: {total}')
