#!/bin/bash
# Resources used: no GPU, 16 GB RAM, up to 1 h wall time.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/step3_select_universe.py
echo "end=$(date -Is)"
