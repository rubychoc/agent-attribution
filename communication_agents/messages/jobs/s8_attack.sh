#!/bin/bash
# Resources used: 1 GPU (48 GB), 32 GB RAM, up to 5 h wall time.
# Step 8 full: array task 0 = eval_k9, 1 = eval_k7. Rephrase + mapping (attacker detection 0.5% and 5%) + reversal,
# then detector + embedding scores. Resumable: every stage skips if its output exists. Outputs D/step8_attacks/<set>/.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
SETS=(eval_k9 eval_k7); S=${SETS[${SLURM_ARRAY_TASK_ID:-0}]}
$PYQ $SRC/s8_attack_score.py --set $S --what marked
$PYQ $SRC/s8_attack_generate.py --set $S
$PYQ $SRC/s8_attack_score.py --set $S --what attacked
echo "end=$(date -Is)"
