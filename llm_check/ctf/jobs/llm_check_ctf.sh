#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 12 h wall time. Several copies may run at once; they share the work.
# Marked sessions (true session, wrong key), then the 300 normal sessions (CTF_NORMAL=1).
set -euo pipefail
cd "${LLMC_HOME:-.}"; PY=${PY:-python}   # llm_check/ctf
$PY code/llm_check_ctf.py
$PY code/llm_check_ctf.py --report || true
CTF_NORMAL=1 $PY code/llm_check_ctf.py
CTF_NORMAL=1 $PY code/llm_check_ctf.py --report || true
