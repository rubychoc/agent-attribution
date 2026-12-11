#!/usr/bin/env bash
#SLX --vram 24
#SLX --time 0-00:10:00
set -euo pipefail
TASK_DIR="/home/gressel/agent-attribution-all/agent-attribution/web_agents/task_completion"
TOPICAL_DIR="/home/gressel/agent-attribution-all/agent-attribution/web_agents/topical_canaries"
PY="/groups/yisroel_dtgroup/Users/gilad/agent_attribution/web_bench/venv/bin/python"
PDIR="$TASK_DIR/data/v2/pilot_strict_map"
cd "$TOPICAL_DIR"
for tag in qwen3_32b qwen35_9b; do
    "$PY" score_docs.py "$PDIR/wrapped_${tag}.jsonl" --out "$PDIR/scores_${tag}"
done
echo "PILOT SCORING DONE"
