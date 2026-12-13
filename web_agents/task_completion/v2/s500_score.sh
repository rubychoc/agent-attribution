#!/usr/bin/env bash
#SLX --vram 24
#SLX --time 0-00:30:00
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(dirname "$SCRIPT_DIR")"
SEMANTIC_DIR="$(dirname "$TASK_DIR")/semantic_canaries"
PY="${PYTHON:-${TOPICAL_PY:-python3}}"
S500="$TASK_DIR/data/v2/scale500"
mkdir -p "$S500/scores"
cd "$SEMANTIC_DIR"
for f in "$S500"/score_inputs/*.jsonl; do
    name="$(basename "$f" .jsonl)"
    echo "=== Scoring $name ==="
    "$PY" score_docs.py "$f" --out "$S500/scores/$name"
done
echo "ALL 500-PAGE SCORING DONE"
