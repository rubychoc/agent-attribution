#!/bin/bash
# Resources used: 1 GPU (96 GB), 64 GB RAM, up to 12 h wall time. Several copies may run at once; they share the work.
set -euo pipefail
cd "${LLMC_HOME:-.}"; PY=${PY:-python}   # llm_check/web
$PY code/llm_check_web.py
$PY code/llm_check_web.py --report || true
