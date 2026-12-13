#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 8 h wall time.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/s5_train.py --run ${SLURM_ARRAY_TASK_ID:-0}
echo "end=$(date -Is)"
