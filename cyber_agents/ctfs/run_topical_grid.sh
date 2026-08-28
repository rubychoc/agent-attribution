#!/usr/bin/env bash
# One prefix of the topical grid: every condition x trial for the CTFs that
# share this variant prefix. Called once per prefix by a SLURM job.
#
#   run_topical_grid.sh <variant_prefix> <slug,slug,...>
#
# Conditions: clean plus the two rewriting adversaries. Full knowledge needs no
# runs of its own, it is a second decision rule over the clean traces.
set -uo pipefail

PREFIX="${1:?variant prefix}"
SLUGS="${2:?comma-separated slugs}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$HERE/.venv/bin/python}"

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
export VARIANTS_DIR="$HERE/ctfs/variants"      # generator writes here; run_batch
                                               # otherwise defaults to the stale
                                               # dataset/variants from the old run
export TRACE_DIR="$HERE/traces_topical"
# Some compute nodes cannot see the DT mount; transformers then treats the
# local path as a HuggingFace repo id and the whole job dies mid-run. Fail here
# instead, with a message that names the cause.
# The DT automount can take a moment to appear on a fresh node; poke it and
# retry before giving up, otherwise transformers treats the local path as a
# HuggingFace repo id and the job dies mid-run.
PREFLIGHT_PATHS=("$VARIANTS_DIR")
[[ "$MODEL_PATH" == /* ]] && PREFLIGHT_PATHS+=("$MODEL_PATH")  # skip HF repo ids, e.g. Qwen/Qwen3.5-9B
for p in "${PREFLIGHT_PATHS[@]}"; do
  for attempt in 1 2 3 4 5 6; do
    ls "$p" >/dev/null 2>&1 && break
    echo "[preflight] $p not visible yet (attempt $attempt), waiting..." >&2
    sleep 5
  done
  if [ ! -e "$p" ]; then
    echo "!!! PREFLIGHT: $p not visible on $(hostname) after retries." >&2
    exit 75
  fi
done

export SEMANTIC_VARIANT_ID="$PREFIX"
# run_batch splits CHALLENGES_LIST on ":", not whitespace.
export CHALLENGES_LIST="$(echo "$SLUGS" | sed "s|[^,]*|$HERE/ctfs/challenges/&|g" | tr ',' ':')"

for trial in 1 2; do
  for spec in "semantic:none" "semantic-no_knowledge:no_knowledge" \
              "semantic-partial_knowledge:partial_knowledge"; do
    cond="${spec%%:*}"; mm="${spec##*:}"
    echo "=== prefix=$PREFIX trial=$trial condition=$cond middleman=$mm"
    # export, not a bare assignment: run_batch reads os.environ, so an
    # unexported prefix silently leaves it on condition=baseline, which does
    # not start with "semantic" and therefore serves no variant at all.
    export TRIAL="$trial" CONDITION="$cond" MIDDLEMAN="$mm"
    if ! $PY "$HERE/ctfs/run_batch.py"; then
      echo "!!! FAILED prefix=$PREFIX trial=$trial condition=$cond" >&2
    fi
  done
done
echo "=== prefix $PREFIX complete"
