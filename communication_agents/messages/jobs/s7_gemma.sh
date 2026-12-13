#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 4 h wall time.
# Step 7: Gemma-4-31B-it (hf backend) on a 10% hash sample of kept planted slots: K semantics on the rewrite + the same
# question on the original (control). Reported only. Fail-soft: writes step7_marked/gemma_verify/SKIPPED and exits 0.
set -uo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
export PYTORCH_ALLOC_CONF=expandable_segments:True   # avoids fragmentation OOM on Gemma-31B
T=${SLURM_ARRAY_TASK_ID:-0}; GV=$OUTD/step7_marked/gemma_verify; mkdir -p $GV
if $PYG $SRC/s4_gemma_verify.py --task $T --ntasks 8 --impl hf --frac 0.10 --sets eval_k9,eval_k7,eval_k5 \
     --planted $OUTD/step7_marked/planted --out $GV --bs 8; then echo "end=$(date -Is)"; exit 0; fi
echo "gemma verify failed on task $T at $(date -Is)" | tee -a $GV/SKIPPED
exit 0
