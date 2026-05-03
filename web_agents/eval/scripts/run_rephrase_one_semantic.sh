#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DATASETS_DIR="${BASE_DIR}/web_agents/datasets/modernBERT_testing_data"
ADV_DIR="${BASE_DIR}/web_agents/datasets/modernBERT_testing_data_adversarial"

DATA_DIR="${DATASETS_DIR}/html_k_semantics"
OUT_DIR="${ADV_DIR}/html_k_semantics"
mkdir -p "${OUT_DIR}"

for input_file in "${DATA_DIR}"/*.json; do
    name=$(basename "${input_file}")
    echo "==> ${name}"
    python paraphrase_html.py \
        --input  "${input_file}" \
        --output "${OUT_DIR}/${name}"
done

echo "Done."
