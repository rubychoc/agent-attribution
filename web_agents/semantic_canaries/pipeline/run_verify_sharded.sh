#!/usr/bin/env bash
#
# run_verify_sharded.sh — continue verify_labels.py across N already-running SLURM
# GPU jobs you hold, one shard per job, in parallel. Mirrors run_sharded_eval.sh's
# pattern (srun --jobid=<JID> --overlap into a job you already hold, so the process
# lands on that job's node and sees exactly that job's GPU as cuda:0).
#
# Jobs can be a MIX of GPU types (e.g. 96GB RTX PRO 6000 Blackwell + 48GB RTX 6000
# Ada) — before launching each shard, its job's actual GPU memory is queried live
# via nvidia-smi and --max-model-len is picked accordingly (BIG_GPU_MAX_MODEL_LEN
# on cards >= SMALL_GPU_THRESHOLD_MIB, else the more conservative
# SMALL_GPU_MAX_MODEL_LEN), so a 48GB card isn't handed a KV-cache budget sized for
# a 96GB one. Everything else (fp8 weights + fp8 KV cache, --text-only) is
# architecturally fine on Ada too — its 4th-gen tensor cores support FP8 natively,
# same as the Blackwell cards. verify_labels.py never truncates regardless of
# --max-model-len: a doc longer than the budget is split into overlapping chunks
# and OR-pooled, so a smaller budget only means more chunking, not lost coverage.
#
# This does NOT touch any stem that already has labeled_verified/{stem}_labeled.json,
# and does NOT touch (or need to know anything about) an existing unsharded
# verify_labels.py process still running elsewhere on its own job — just pass its
# CURRENT stem via --skip-stem so the new shards don't duplicate work on it. That
# process keeps running unmodified; once it reaches later stems it'll find them
# already done (by these shards) and skip them itself, so it converges to a no-op.
#
# Each shard writes ISOLATED verification_cache/summary/disagreements.<tag>.json
# files (via verify_labels.py --shard-tag), so shards never clobber each other's
# (or the existing unsharded run's) shared-state writes. labeled_verified/{stem}
# files are naturally disjoint (each stem belongs to exactly one shard) and need
# no isolation. Merge the accounting files with merge_verification_shards.py ONLY
# after every shard, tagged and untagged alike, has fully exited.
#
# Usage:
#   ./run_verify_sharded.sh --skip-stem education_academic_institution 19468967 19468965
#
#   SKIP_STEM can also be omitted if nothing else is currently mid-stem.
#   Add more job IDs to shard across more GPUs (Blackwell and Ada job IDs can be
#   freely mixed in the same invocation); the stem list is split that many ways.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# pipeline/ -> semantic_canaries/ -> web_agents/. TOPICAL_DATA_DIR overrides the
# dataset root when the (unshipped) corpora live outside the repo.
WEB_AGENTS_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASETS_DIR="${TOPICAL_DATA_DIR:-$WEB_AGENTS_DIR/datasets}"

# ---------------------------------------------------------------------------
# Config (override via env) — mirrors the exact flags the primary run was launched with.
# ---------------------------------------------------------------------------
PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-$DATASETS_DIR/modernBERT_training_data_topical}"
VERIFY="${VERIFY:-$SCRIPT_DIR/verify_labels.py}"
PLANNER="${PLANNER:-$SCRIPT_DIR/plan_verify_shards.py}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/verify_shard_logs}"

MODEL="${MODEL:-${VERIFIER_MODEL:-gemma-4-31B-it}}"
BACKEND="${BACKEND:-vllm}"
QUANTIZATION="${QUANTIZATION:-fp8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

# Per-GPU-size --max-model-len profile. gemma-4-31B-it's fp8 weights are ~31 GiB, so a
# 96GB card has ~53 GiB left for fp8 KV cache (measured: 372k tokens @ 65536 ctx) while
# a 48GB card only has roughly a third of that — 65536 would leave near-zero concurrency
# (maybe not even fit at all once activations/CUDA-graph memory are accounted for).
# 32768 covers ~95%+ of this corpus's docs unchunked (measured token-length percentiles)
# and leaves real headroom for concurrent requests on a 48GB card.
SMALL_GPU_THRESHOLD_MIB="${SMALL_GPU_THRESHOLD_MIB:-80000}"
BIG_GPU_MAX_MODEL_LEN="${BIG_GPU_MAX_MODEL_LEN:-65536}"
SMALL_GPU_MAX_MODEL_LEN="${SMALL_GPU_MAX_MODEL_LEN:-32768}"

SKIP_STEMS=()
JOBIDS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --skip-stem) SKIP_STEMS+=("$2"); shift 2 ;;
        *) JOBIDS+=("$1"); shift ;;
    esac
done

if [ "${#JOBIDS[@]}" -lt 1 ]; then
    echo "Usage: $0 [--skip-stem STEM ...] <jobid> [<jobid> ...]" >&2
    echo "  Pass the SLURM job IDs of the GPU jobs you already hold." >&2
    exit 1
fi
N="${#JOBIDS[@]}"
mkdir -p "$LOG_DIR"

SKIP_ARGS=()
for s in "${SKIP_STEMS[@]:-}"; do
    [ -n "$s" ] && SKIP_ARGS+=(--skip-stem "$s")
done

echo "=================================================================="
echo " Sharded verify_labels.py continuation across $N SLURM GPU jobs"
echo " Jobs      : ${JOBIDS[*]}"
echo " Data dir  : $DATA_DIR"
echo " Skip stem : ${SKIP_STEMS[*]:-<none>}"
echo "=================================================================="

# ---------------------------------------------------------------------------
# 1. Plan: split remaining (not-yet-verified, not-skipped) stems into N groups,
#    balanced by doc count. Via a temp file, not process substitution — mapfile
#    from <(...) races the writer's stdout flush under `set -o pipefail` and can
#    abort the script on a harmless BrokenPipeError from the planner's exit.
# ---------------------------------------------------------------------------
PLAN_FILE="$(mktemp)"
trap 'rm -f "$PLAN_FILE"' EXIT
"$PYTHON" "$PLANNER" --data-dir "$DATA_DIR" --num-shards "$N" "${SKIP_ARGS[@]}" > "$PLAN_FILE"
mapfile -t STEM_GROUPS < "$PLAN_FILE" || true

if [ "${#STEM_GROUPS[@]}" -ne "$N" ]; then
    echo "!! planner returned ${#STEM_GROUPS[@]} groups, expected $N" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. Launch one shard per job, in parallel. Each job's GPU memory is queried live
#    (jobs may be a mix of GPU types) to pick a --max-model-len that safely fits.
# ---------------------------------------------------------------------------
declare -a PIDS

gpu_mem_mib() {
    # Prints the job's GPU total memory in MiB (bare integer), or nothing on failure.
    # The srun wrapper on this cluster prints a banner before the command's own
    # stdout, so `tail -n 1` reliably isolates the actual nvidia-smi query result.
    srun --jobid="$1" --overlap --ntasks=1 --gres=gpu:1 \
        nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null \
        | tail -n 1 | tr -dc '0-9'
}

launch_shard() {
    local i="$1" jid="$2" stems="$3"
    local tag="shard${i}"
    local log="$LOG_DIR/shard_${i}_job_${jid}.log"

    if [ -z "$stems" ]; then
        echo ">> shard $i -> job $jid   (nothing assigned, skipping)"
        return 0
    fi

    local mem_mib this_max_len
    mem_mib="$(gpu_mem_mib "$jid")"
    if [ -n "$mem_mib" ] && [ "$mem_mib" -ge "$SMALL_GPU_THRESHOLD_MIB" ] 2>/dev/null; then
        this_max_len="$BIG_GPU_MAX_MODEL_LEN"
    else
        # Unknown or below-threshold memory -> fail safe to the conservative profile.
        this_max_len="$SMALL_GPU_MAX_MODEL_LEN"
    fi

    echo ">> shard $i -> job $jid   tag=$tag   gpu_mem=${mem_mib:-unknown}MiB   max_model_len=$this_max_len   log: $log"
    echo "   stems: $stems"
    srun --jobid="$jid" --overlap --ntasks=1 --gres=gpu:1 \
        "$PYTHON" "$VERIFY" \
            --data-dir              "$DATA_DIR" \
            --backend                "$BACKEND" \
            --model                  "$MODEL" \
            --text-only \
            --quantization           "$QUANTIZATION" \
            --kv-cache-dtype         "$KV_CACHE_DTYPE" \
            --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
            --max-model-len          "$this_max_len" \
            --stems                  "$stems" \
            --shard-tag              "$tag" \
        > "$log" 2>&1 &
    PIDS[$i]=$!
}

for i in "${!JOBIDS[@]}"; do
    launch_shard "$i" "${JOBIDS[$i]}" "${STEM_GROUPS[$i]}"
done

echo ""
echo ">> Shards launched. Waiting for all to finish ..."
echo "   (tail -f $LOG_DIR/shard_*.log to watch progress, or ./verify_progress.sh)"

FAIL=0
for i in "${!JOBIDS[@]}"; do
    [ -z "${PIDS[$i]:-}" ] && continue
    if wait "${PIDS[$i]}"; then
        echo "   shard $i (job ${JOBIDS[$i]}) DONE"
    else
        echo "   shard $i (job ${JOBIDS[$i]}) FAILED — see $LOG_DIR/shard_${i}_job_${JOBIDS[$i]}.log" >&2
        FAIL=1
    fi
done

echo ""
if [ "$FAIL" -ne 0 ]; then
    echo "!! One or more shards failed (see logs). Re-running this script is safe — " >&2
    echo "   already-written labeled_verified/{stem}_labeled.json files are skipped." >&2
    exit 1
fi

echo "=================================================================="
echo " All requested shards done."
echo " If any OTHER (untagged / --skip-stem'd) verify_labels.py process is still"
echo " running against $DATA_DIR, wait for it to exit before merging — merging"
echo " while it's still checkpointing just gets overwritten by its next write."
echo ""
echo " Once EVERY process has exited, merge the accounting files with:"
echo "   $PYTHON $SCRIPT_DIR/merge_verification_shards.py --data-dir '$DATA_DIR'"
echo "=================================================================="
