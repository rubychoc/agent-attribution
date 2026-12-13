#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 2 h wall time.
# Step 5: score the natural calib split; also picks the best sweep run (step5/best_run.json).
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
D4=$OUTD/step4/datasets; S5=$OUTD/step5/scores
$PYQ $SRC/s5_score.py --input $D4/calib_natural.jsonl --out $S5/calib_natural
echo "end=$(date -Is)"
