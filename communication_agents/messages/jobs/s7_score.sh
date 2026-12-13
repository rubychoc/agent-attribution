#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 2 h wall time.
# Step 7: assemble the kept planted messages (CPU part), then score rewrites AND originals with the step-5 detector
# (model from step5/best_run.json, passed explicitly so best_run.json is not rewritten).
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/s7_assemble.py
MODEL=$OUTD/step5/runs/$($PYQ -c "import json,os;print(os.path.basename(json.load(open('$OUTD/step5/best_run.json'))['run_dir']))")/best
DS=$OUTD/step7_marked/datasets; SC=$OUTD/step7_marked/scores; mkdir -p $SC
$PYQ $SRC/s5_score.py --model $MODEL --input $DS/eval_k{5,7,9}.jsonl $DS/eval_k{5,7,9}_orig.jsonl \
   --out $SC/eval_k{5,7,9} $SC/eval_k{5,7,9}_orig
echo "end=$(date -Is)"
