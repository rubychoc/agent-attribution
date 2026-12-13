#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 12 h wall time.
# Gemma-4-31B-it with the hf backend. Fail-soft: on failure write step3_label/gemma/SKIPPED and exit 0,
# so the report still runs (kappa columns then NaN for the missing candidates).
set -uo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
T=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p $OUTD/step3_label/gemma
if $PYG $SRC/step3_label.py --model gemma --impl hf --task $T --ntasks 8; then echo "end=$(date -Is)"; exit 0; fi
echo "gemma hf failed on task $T at $(date -Is)" | tee -a $OUTD/step3_label/gemma/SKIPPED
exit 0
