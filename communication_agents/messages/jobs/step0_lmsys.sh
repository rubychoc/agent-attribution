#!/bin/bash
# Resources used: no GPU, 48 GB RAM, up to 3 h wall time.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/step0_lmsys.py
echo "end=$(date -Is)"
