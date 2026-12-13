#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 12 h wall time.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/step2_label.py --model qwen --task ${SLURM_ARRAY_TASK_ID:-0} --ntasks 8
echo "end=$(date -Is)"
