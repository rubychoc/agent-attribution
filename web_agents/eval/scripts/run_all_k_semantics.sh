#!/usr/bin/env bash
# Generate 1000 docs for k semantics, for k in 1 3 5 7 9.
# Each k gets its own output file in test_data/html_k_semantics/<k>_semantics.json
# Usage: bash run_all_k_semantics.sh [--max-items N] [--workers N]

set -e
cd "$(dirname "$0")"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DATASETS_DIR="${BASE_DIR}/web_agents/datasets/modernBERT_testing_data"

EXTRA_ARGS="$@"   # forward any extra flags, e.g. --max-items 100 --workers 8

for K in 13; do
    echo "========================================"
    echo "Running k=$K semantics"
    echo "========================================"
    python create_k_dataset.py --k "$K" --max-items 1000 --input "${DATASETS_DIR}/neg_test.json" --output "${DATASETS_DIR}/html_k_semantics/${K}_semantics.json" $EXTRA_ARGS
done

echo "All k values done."
