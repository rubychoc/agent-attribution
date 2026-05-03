#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DATASETS_DIR="${BASE_DIR}/web_agents/datasets/modernBERT_testing_data"
CANARIES_DIR="${BASE_DIR}/web_agents/semantic_canaries"
MODELS_DIR="${BASE_DIR}/models/modernBERT_semantic_detector"

DATA_DIR="${DATASETS_DIR}/html_k_semantics"
OUT_BASE="${CANARIES_DIR}/results"

for k in 3 5 7 9 11 13; do
    for fpr in 0.01; do
        out_dir="${OUT_BASE}/fpr${fpr}"
        mkdir -p "${out_dir}"
        echo "==> k=${k}  fpr=${fpr}"
        python eval_modernbert.py \
            --input_file "${DATA_DIR}/${k}_semantics.json" \
            --fpr_target "${fpr}" \
            --output "${out_dir}/k${k}.json" \
            --threshold_file "${CANARIES_DIR}/threshold_sweep.json" \
            --checkpoint "${MODELS_DIR}/best_model.pt"
    done
done

echo "Done."
