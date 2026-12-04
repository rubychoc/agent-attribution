#!/usr/bin/env bash
#SLX --vram 48
# Step 2b on GPU: one array task per (source, adversary); see wrap.py TASKS.
# Submit through slurmx with array="0-3".
set -euo pipefail
cd /home/lenga/ruby_proj/web_agents/task_completion
../../cyber_agents/.venv/bin/python wrap.py --task "${SLURM_ARRAY_TASK_ID:-0}"
