#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 14 h wall time. Several copies may run at once; they share the work.
# Communication LLM check (k=9, 10% per-semantic cutoffs): true sessions, flagged innocent chats, look-alikes,
# with and without the rewording attack. Then the report.
set -euo pipefail
cd "${LLMC_HOME:-.}"; PY=${PY:-python}
$PY code/llm_check_comm.py
$PY code/llm_check_comm.py --report || true
