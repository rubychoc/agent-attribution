#!/usr/bin/env bash
#SLX --vram 48
# Step 2b on GPU: one array task per (source, adversary); see wrap.py TASKS.
# Submit through slurmx with array="0-3".
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
cd "$HERE"
"$PY" wrap.py --task "${SLURM_ARRAY_TASK_ID:-0}"
