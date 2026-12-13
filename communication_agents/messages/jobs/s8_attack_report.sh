#!/bin/bash
# Resources used: no GPU, 16 GB RAM, up to 1 h wall time.
# Step 8 report (CPU): results/step8_attacks/{attack_report.md,attack_metrics.json,examples.md}
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/s8_attack_report.py --sets eval_k9 eval_k7
echo "end=$(date -Is)"
