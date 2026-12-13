#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 12 h wall time.
# Step 7: fused Qwen natural labels (candidate pool only) + planting of eval_k9/k7/k5 for task $SLURM_ARRAY_TASK_ID of 8.
# Resumable: finished label blocks and slot chunks are skipped.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/s7_plant.py --task ${SLURM_ARRAY_TASK_ID:-0} --ntasks 8
echo "end=$(date -Is)"
