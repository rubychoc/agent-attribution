#!/usr/bin/env bash
#SLX --vram 24
#SLX --time 0-00:10:00
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(dirname "$SCRIPT_DIR")"
SEMANTIC_DIR="$(dirname "$TASK_DIR")/semantic_canaries"
PY="${PYTHON:-${TOPICAL_PY:-python3}}"
PDIR="$TASK_DIR/data/v2/pilot_strict_map"
cd "$SEMANTIC_DIR"
for tag in qwen3_32b qwen35_9b; do
    "$PY" score_docs.py "$PDIR/wrapped_${tag}.jsonl" --out "$PDIR/scores_${tag}"
done
echo "PILOT SCORING DONE"
