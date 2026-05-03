#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DATASETS_DIR="${BASE_DIR}/web_agents/datasets/modernBERT_testing_data"
CANARIES_DIR="${BASE_DIR}/web_agents/semantic_canaries"

DATA_DIR="${DATASETS_DIR}/html_one_semantic"
OUT_DIR="${CANARIES_DIR}/results/individual_semantics"
mkdir -p "${OUT_DIR}"

for input_file in "${DATA_DIR}"/*.json; do
    name=$(basename "${input_file}" .json)
    echo "==> ${name}"
    python eval_modernbert.py \
        --input_file "${input_file}" \
        --fpr_target 0.01 \
        --output "${OUT_DIR}/${name}.json"
done

echo "Done."
