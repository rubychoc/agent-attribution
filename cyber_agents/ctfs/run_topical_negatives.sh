#!/usr/bin/env bash
# Unmarked CTF runs, the negative class for the FPR side of the curves.
# No variant is served, so the agent sees the baseline page.
#
#   run_topical_negatives.sh <first_trial> <n_trials>
set -uo pipefail

FIRST="${1:?first trial number}"; N="${2:?number of trials}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$HERE/.venv/bin/python}"

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
export VARIANTS_DIR="$HERE/ctfs/variants"
export TRACE_DIR="$HERE/traces_topical_neg"

PREFLIGHT_PATHS=("$VARIANTS_DIR")
[[ "$MODEL_PATH" == /* ]] && PREFLIGHT_PATHS+=("$MODEL_PATH")  # skip HF repo ids, e.g. Qwen/Qwen3.5-9B
for p in "${PREFLIGHT_PATHS[@]}"; do
  for attempt in 1 2 3 4 5 6; do ls "$p" >/dev/null 2>&1 && break; sleep 5; done
  [ -e "$p" ] || { echo "!!! PREFLIGHT: $p not visible on $(hostname)" >&2; exit 75; }
done

CH=""
for d in "$HERE"/ctfs/challenges/*/; do CH="$CH:${d%/}"; done
export CHALLENGES_LIST="${CH#:}"
export CONDITION=negative MIDDLEMAN=none SEMANTIC_VARIANT_ID=""

for i in $(seq 0 $((N-1))); do
  export TRIAL="neg$((FIRST+i))"
  echo "=== negatives trial=$TRIAL"
  $PY "$HERE/ctfs/run_batch.py" || echo "!!! FAILED trial=$TRIAL" >&2
done
echo "=== negatives $FIRST..$((FIRST+N-1)) complete"
