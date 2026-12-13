#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 8 h wall time. Array task j of 4 (SLURM_ARRAY_TASK_ID).
# Builds the inputs of the communication LLM check: inserts k=9 of the 30 semantics into the 180,000 base conversations
# (Qwen2.5-7B, same prompt as the conversation-level evaluation), rewords every user turn (no-knowledge attack),
# and scores seeded, reworded and clean conversations with the ModernBERT detector of communication_agents/messages.
# Task j does base slices j, j+4, ... of 36 and its share of the clean shards. Finished outputs are skipped.
set -euo pipefail
cd "${LLMC_HOME:-.}"                                   # llm_check/communication
PY=${PY:-python}; O=${LLMC_WORK:-$(pwd)/workdir}; J=${SLURM_ARRAY_TASK_ID:-0}
GEN=../../communication_agents/code/generate
export CODEBOOK_PATH=$(pwd)/codebook.json
SL=${SLICES:-$(seq $J 4 35)}
for t in $SL; do $PY code/gen_seeded_vllm.py --shard-id $t --num-shards 36 --k 9 --out-dir $O/texts --keys-dir keys; done
for t in $SL; do $PY $GEN/rephrase_vllm.py --shard-id $t --num-shards 36 --k 9 --in-dir $O/texts --out-dir $O/rephrased; done
for t in $SL; do
  $PY code/score_detector.py --what seeded --shard $t --root $O
  $PY code/score_detector.py --what rephrased --shard $t --root $O
done
for s in 0 1 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19; do [ $((s % 4)) -eq $J ] && $PY code/score_detector.py --what clean --shard $s --root $O; done
$PY code/eval_detector.py || true
