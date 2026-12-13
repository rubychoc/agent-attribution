#!/bin/bash
# Resources used: no GPU, 16 GB RAM, up to 1 h wall time.
# Step 7: marked report + TPR plots (CPU). Rerun after the Gemma job to add the Gemma section (s7_report_gemma.sh does).
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
# usage: s7_report.sh [gemma]   (with 'gemma': first summarise the finished Gemma check and include it)
if [ "${1:-}" = gemma ]; then
  $PYQ $SRC/s7_gemma_report.py
  $PYQ $SRC/s7_marked_report.py
else
  $PYQ $SRC/s7_marked_report.py --gemma /nonexistent
fi
$PYQ $SRC/plot_paper_panels.py --tpr
echo "end=$(date -Is)"
