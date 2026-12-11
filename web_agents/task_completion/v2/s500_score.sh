#!/usr/bin/env bash
#SLX --vram 24
#SLX --time 0-00:30:00
set -euo pipefail
TASK_DIR="/home/gressel/agent-attribution-all/agent-attribution/web_agents/task_completion"
TOPICAL_DIR="/home/gressel/agent-attribution-all/agent-attribution/web_agents/topical_canaries"
PY="/groups/yisroel_dtgroup/Users/gilad/agent_attribution/web_bench/venv/bin/python"
S500="$TASK_DIR/data/v2/scale500"
mkdir -p "$S500/scores"
cd "$TOPICAL_DIR"
for f in "$S500"/score_inputs/*.jsonl; do
    name="$(basename "$f" .jsonl)"
    echo "=== Scoring $name ==="
    "$PY" score_docs.py "$f" --out "$S500/scores/$name"
done
echo "ALL 500-PAGE SCORING DONE"
