#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 6 h wall time. Several copies may run at once.
# Communication LLM check, wrong key: marked chats of other authorities flagged under a key they do not carry.
set -euo pipefail
cd "${LLMC_HOME:-.}"; PY=${PY:-python}
$PY code/llm_check_comm_wrongkey.py
$PY code/llm_check_comm_wrongkey.py --report || true
