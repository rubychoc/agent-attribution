#!/usr/bin/env bash
#SLX --card rtx_6000
# rtx_6000, not rtx_pro_6000: the scorer venv's torch has no sm_120 (Blackwell) kernels.
# Step 4b: score every exported condition with the 28-head topical detector.
# Submit through slurmx: submit_job(script_path="score.sh") or `slurmx submit score.sh`.
set -euo pipefail
HERE=/home/lenga/ruby_proj/web_agents/task_completion
TOPICAL=/home/lenga/ruby_proj/web_agents/topical_canaries
PY=/home/lenga/ruby_proj/.venv/bin/python
mkdir -p "$HERE/data/scores"
cd "$TOPICAL"
for f in "$HERE"/data/score_inputs/*.jsonl; do
    name=$(basename "$f" .jsonl)
    $PY score_docs.py "$f" --out "$HERE/data/scores/$name"
done
echo done
