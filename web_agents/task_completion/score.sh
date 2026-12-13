#!/usr/bin/env bash
#SLX --card rtx_6000
# Step 4b: score every exported condition with the 28-head topical detector.
# Submit through slurmx: submit_job(script_path="score.sh") or `slurmx submit score.sh`.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEMANTIC="$(dirname "$HERE")/semantic_canaries"
PY="${PYTHON:-python3}"
mkdir -p "$HERE/data/scores"
cd "$SEMANTIC"
for f in "$HERE"/data/score_inputs/*.jsonl; do
    name=$(basename "$f" .jsonl)
    "$PY" score_docs.py "$f" --out "$HERE/data/scores/$name"
done
echo done
