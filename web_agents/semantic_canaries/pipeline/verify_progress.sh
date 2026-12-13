#!/usr/bin/env bash
# verify_progress.sh — show how many stems verify_labels.py has finished (across
# the primary run and every shard) and each shard's latest logged progress line.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# pipeline/ -> semantic_canaries/ -> web_agents/. TOPICAL_DATA_DIR overrides the
# dataset root when the (unshipped) corpora live outside the repo.
WEB_AGENTS_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASETS_DIR="${TOPICAL_DATA_DIR:-$WEB_AGENTS_DIR/datasets}"
DATA_DIR="${DATA_DIR:-$DATASETS_DIR/modernBERT_training_data_topical}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/verify_shard_logs}"

TOTAL=$(ls "$DATA_DIR/labeled" | grep -c '_labeled\.json$' || true)
DONE=$(ls "$DATA_DIR/labeled_verified" 2>/dev/null | grep -c '_labeled\.json$' || true)
echo "stems verified: $DONE / $TOTAL"
echo

if [ -d "$LOG_DIR" ]; then
    echo "-- shard logs (latest line) --"
    for log in "$LOG_DIR"/shard_*.log "$LOG_DIR"/rebalance_*.log; do
        [ -e "$log" ] || continue
        last=$( { grep -o "\[[a-zA-Z0-9_]*\] [0-9]*/[0-9]* ([0-9]*s elapsed)\|\[skip\][^$]*\|\[done\][^$]*\|Stems to verify: \[[^]]*\]" "$log" || true; } | tail -n 1)
        mtime=$(stat -c '%Y' "$log" 2>/dev/null || echo 0)
        age=$(( $(date +%s) - mtime ))
        stale=""
        [ "$age" -gt 120 ] && stale="  (no output in ${age}s — check it's still alive)"
        printf "  %-30s %s%s\n" "$(basename "$log")" "${last:-<starting up>}" "$stale"
    done
fi
