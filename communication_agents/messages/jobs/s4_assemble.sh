#!/bin/bash
# Resources used: no GPU, 32 GB RAM, up to 2 h wall time.
set -euo pipefail
source "${COMM_MSG_HOME:-.}/jobs/env.sh"   # run from communication_agents/messages
$PYQ $SRC/s4_assemble.py
echo "end=$(date -Is)"
