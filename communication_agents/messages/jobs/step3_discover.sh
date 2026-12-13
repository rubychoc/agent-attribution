#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 4 h wall time.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/step3_discover.py --task ${SLURM_ARRAY_TASK_ID:-0} --ntasks 4
echo "end=$(date -Is)"
