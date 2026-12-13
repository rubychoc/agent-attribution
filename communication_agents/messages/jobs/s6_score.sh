#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 2 h wall time.
# Step 6: score the unmarked test split with the chosen detector (step5/best_run.json; run2).
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
mkdir -p $OUTD/step6/scores
$PYQ $SRC/s5_score.py --input $OUTD/data/splits/test_unmarked.jsonl --out $OUTD/step6/scores/test_unmarked
echo "end=$(date -Is)"
