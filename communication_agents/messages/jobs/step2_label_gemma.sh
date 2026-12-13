#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 12 h wall time.
# Fail-soft: if no Gemma-4 implementation loads, write step2/gemma/SKIPPED and exit 0 so the report still runs.
set -uo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
T=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p $OUTD/step2/gemma
order="vllm vllm_tf hf"
if [ -s $OUTD/smoke/gemma_impl.txt ]; then w=$(cat $OUTD/smoke/gemma_impl.txt); order="$w $(echo $order | tr ' ' '\n' | grep -vx "$w" | tr '\n' ' ')"; fi
for impl in $order; do
  echo "trying gemma impl=$impl"
  if $PYG $SRC/step2_label.py --model gemma --impl $impl --task $T --ntasks 4; then echo "gemma done with $impl"; echo "end=$(date -Is)"; exit 0; fi
  echo "gemma impl $impl failed"
done
echo "all gemma implementations failed on task $T" | tee -a $OUTD/step2/gemma/SKIPPED
exit 0
