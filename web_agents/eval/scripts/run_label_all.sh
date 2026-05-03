#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TRAINING_DIR="${BASE_DIR}/web_agents/datasets/modernBERT_training_data"

DATA_DIR="${TRAINING_DIR}"
OUT_DIR="${TRAINING_DIR}/labeled"
mkdir -p "$OUT_DIR"

for input_file in "$DATA_DIR"/*.json; do
    basename=$(basename "$input_file" .json)

    output_file="$OUT_DIR/${basename}_labeled.json"

    # Determine --max-items based on file naming convention
    if [[ "$basename" == "neg_train" ]]; then
        max_items_arg=""                      # all items
    elif [[ "$basename" =~ ^[0-9]+_semantics$ ]]; then
        max_items_arg="--max-items 500"       # {k}_semantics files
    else
        max_items_arg="--max-items 350"       # named-semantic files
    fi

    echo "Labeling: $basename → $output_file (${max_items_arg:-all items})"
    python label_dataset.py \
        --input "$input_file" \
        --output "$output_file" \
        --agent-content \
        --id-field conv_id \
        $max_items_arg
done

echo "All done."
