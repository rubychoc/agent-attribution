#!/usr/bin/env bash
#
# run_verify_seeded_sharded.sh — run verify_seeded_labels.py across N already-running
# SLURM GPU jobs you hold, one shard per job, in parallel. Same srun --jobid --overlap
# pattern as run_verify_sharded.sh (the process lands on that job's node and sees
# exactly that job's GPU as cuda:0).
#
# Difference from run_verify_sharded.sh: there are only 5 stems here, so the work is
# split by DOCUMENT, not by stem. Every shard derives the same deterministic
# assignment itself from --shard-index/--shard-count/--shard-weights, so no planner
# step is needed and shards never overlap.
#
# Jobs may mix GPU types. Each job's GPU memory is queried live via nvidia-smi to pick
# --max-model-len (a 48GB Ada card cannot take the KV budget a 96GB Blackwell can), and
# WEIGHTS default to giving big cards ~10x the documents of small ones — measured on the
# training run, where an Ada shard managed ~10 tok/s against a Blackwell's ~100-130.
# verify_seeded_labels.py never truncates regardless of --max-model-len: a longer doc is
# split into overlapping chunks and OR-pooled, so a smaller budget only means more chunks.
#
# Each shard writes its own partial + verdict cache under
# <out-dir>/_verify_work/, so nothing is clobbered and nothing lands in the output
# dataset dir until you merge. Re-running this script resumes: documents already in a
# shard's partial file are skipped.
#
# Usage:
#   ./run_verify_seeded_sharded.sh <big_jobid> [<big_jobid> ...] -- <small_jobid> [...]
#   ./run_verify_seeded_sharded.sh 19468968 19469044 19469045 -- 19470563 19470564 ...
#
#   Jobs before `--` are treated as fast (weight $BIG_WEIGHT), after as slow
#   (weight $SMALL_WEIGHT). Without a `--`, all jobs are weighted equally.
#
# After every shard exits:
#   python merge_seeded_shards.py --require-complete
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# pipeline/ -> semantic_canaries/ -> web_agents/. TOPICAL_DATA_DIR overrides the
# dataset root when the (unshipped) corpora live outside the repo.
WEB_AGENTS_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASETS_DIR="${TOPICAL_DATA_DIR:-$WEB_AGENTS_DIR/datasets}"

PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-$DATASETS_DIR/modernBERT_testing_data_topical}"
OUT_DIR="${OUT_DIR:-$DATASETS_DIR/modernBERT_testing_data_topical_verified}"
VERIFY="${VERIFY:-$SCRIPT_DIR/verify_seeded_labels.py}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/verify_seeded_logs}"

MODEL="${MODEL:-${VERIFIER_MODEL:-gemma-4-31B-it}}"
BACKEND="${BACKEND:-vllm}"
QUANTIZATION="${QUANTIZATION:-fp8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

SMALL_GPU_THRESHOLD_MIB="${SMALL_GPU_THRESHOLD_MIB:-80000}"
BIG_GPU_MAX_MODEL_LEN="${BIG_GPU_MAX_MODEL_LEN:-65536}"
SMALL_GPU_MAX_MODEL_LEN="${SMALL_GPU_MAX_MODEL_LEN:-32768}"
BIG_WEIGHT="${BIG_WEIGHT:-10}"
SMALL_WEIGHT="${SMALL_WEIGHT:-1}"

JOBIDS=()
WEIGHTS=()
SEEN_SEP=0
for a in "$@"; do
    if [ "$a" = "--" ]; then SEEN_SEP=1; continue; fi
    JOBIDS+=("$a")
    if [ "$SEEN_SEP" -eq 1 ]; then WEIGHTS+=("$SMALL_WEIGHT"); else WEIGHTS+=("$BIG_WEIGHT"); fi
done

if [ "${#JOBIDS[@]}" -lt 1 ]; then
    echo "Usage: $0 <fast_jobid> [...] [-- <slow_jobid> [...]]" >&2
    exit 1
fi
N="${#JOBIDS[@]}"
# No `--` given: every job weighted the same (BIG_WEIGHT for all is equivalent to 1,1,..).
WEIGHT_SPEC="$(IFS=,; echo "${WEIGHTS[*]}")"
mkdir -p "$LOG_DIR" "$OUT_DIR"

echo "=================================================================="
echo " Seed-only verification across $N SLURM GPU jobs"
echo " Jobs    : ${JOBIDS[*]}"
echo " Weights : $WEIGHT_SPEC"
echo " Source  : $DATA_DIR"
echo " Output  : $OUT_DIR"
echo "=================================================================="

declare -a PIDS

gpu_mem_mib() {
    # The srun wrapper prints a banner before the command's stdout, so tail -n 1
    # isolates the nvidia-smi result.
    srun --jobid="$1" --overlap --ntasks=1 --gres=gpu:1 \
        nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
        | tail -n 1 | tr -dc '0-9'
}

launch_shard() {
    local i="$1" jid="$2"
    local tag="shard${i}"
    local log="$LOG_DIR/shard_${i}_job_${jid}.log"

    local mem_mib this_max_len
    mem_mib="$(gpu_mem_mib "$jid")"
    if [ -n "$mem_mib" ] && [ "$mem_mib" -ge "$SMALL_GPU_THRESHOLD_MIB" ] 2>/dev/null; then
        this_max_len="$BIG_GPU_MAX_MODEL_LEN"
    else
        this_max_len="$SMALL_GPU_MAX_MODEL_LEN"   # unknown memory -> fail safe to small
    fi

    echo ">> shard $i -> job $jid  tag=$tag  weight=${WEIGHTS[$i]}  gpu_mem=${mem_mib:-unknown}MiB  max_model_len=$this_max_len"
    echo "   log: $log"
    srun --jobid="$jid" --overlap --ntasks=1 --gres=gpu:1 \
        "$PYTHON" "$VERIFY" \
            --data-dir               "$DATA_DIR" \
            --out-dir                "$OUT_DIR" \
            --backend                "$BACKEND" \
            --model                  "$MODEL" \
            --text-only \
            --quantization           "$QUANTIZATION" \
            --kv-cache-dtype         "$KV_CACHE_DTYPE" \
            --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
            --max-model-len          "$this_max_len" \
            --shard-index            "$i" \
            --shard-count            "$N" \
            --shard-weights          "$WEIGHT_SPEC" \
            --shard-tag              "$tag" \
        > "$log" 2>&1 &
    PIDS[$i]=$!
}

for i in "${!JOBIDS[@]}"; do
    launch_shard "$i" "${JOBIDS[$i]}"
done

echo ""
echo ">> Shards launched. Waiting ... (tail -f $LOG_DIR/shard_*.log)"

FAIL=0
for i in "${!JOBIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "   shard $i (job ${JOBIDS[$i]}) DONE"
    else
        echo "   shard $i (job ${JOBIDS[$i]}) FAILED — see $LOG_DIR/shard_${i}_job_${JOBIDS[$i]}.log" >&2
        FAIL=1
    fi
done

echo ""
if [ "$FAIL" -ne 0 ]; then
    echo "!! One or more shards failed. Re-running this script is safe: each shard resumes" >&2
    echo "   from its partial file and its verdict cache." >&2
    exit 1
fi

echo "=================================================================="
echo " All shards done. Merge into the final dataset with:"
echo "   $PYTHON $SCRIPT_DIR/merge_seeded_shards.py --require-complete"
echo "=================================================================="
