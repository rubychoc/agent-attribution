#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SPEED_TEST_DIR="${BASE_DIR}/web_agents/speed_test"
DATA_FILE="${BASE_DIR}/web_agents/datasets/html_with_lexical_canaries.json"

# Run the experiment
cd "${SPEED_TEST_DIR}"
python run_experiments.py \
    --sources "${DATA_FILE}" \
    --sizes 2000 5000 7000 10000 13000 \
    --n-searches 2000 \
    --seed 442 \
    --engines 1 2 \
    --flush-every 50 \
    --output-dir results/