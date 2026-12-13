#!/usr/bin/env bash
#SLX --vram 24
#SLX --time 0-00:30:00
# Step 5b: Score every exported v2 condition with the 28-head topical ModernBERT.
# Submit via slurmx: slurmx submit --priority deadline v2/score_v2.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK_DIR="$(dirname "$SCRIPT_DIR")"
SEMANTIC_DIR="$(dirname "$TASK_DIR")/semantic_canaries"
PY="${PYTHON:-${TOPICAL_PY:-python3}}"

mkdir -p "$TASK_DIR/data/v2/scores"
cd "$SEMANTIC_DIR"
for f in "$TASK_DIR"/data/v2/score_inputs/*.jsonl; do
    name="$(basename "$f" .jsonl)"
    echo "=== Scoring $name ==="
    "$PY" score_docs.py "$f" --out "$TASK_DIR/data/v2/scores/$name"
done
echo "ALL SCORING DONE"
