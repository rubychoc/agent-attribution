#!/usr/bin/env bash
# Generate 500 docs with k=1 for every semantic in the codebook, one at a time.
# Each semantic gets its own output file in test_data/html_1_semantics/<semantic>.json
# Usage: bash run_all_1_semantics.sh [--max-items N] [--workers N]

set -e
cd "$(dirname "$0")"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DATASETS_DIR="${BASE_DIR}/web_agents/datasets/modernBERT_testing_data"

SEMANTICS=(
    seo_keyword_heavy
    shopify_themed
    above_the_fold_priority
    ad_saturated
    bootstrap_framework
    broken_links
    compliance_legal_info
    highly_informational_page
    landing_page_style
    media_consumption_focus
    sidebar_contextual
    transactional_page
    trust_performance
    urgency_signaling
    web_1_0_design
)

#save in directory test_data/html_one_semantic  
EXTRA_ARGS="$@"   # forward any extra flags, e.g. --max-items 100 --workers 8

for SEMANTIC in "${SEMANTICS[@]}"; do
    echo "========================================"
    echo "Running semantic: $SEMANTIC"
    echo "========================================"
    python create_k_dataset.py --semantic "$SEMANTIC" --max-items 1000 --input "${DATASETS_DIR}/neg_test.json" --output "${DATASETS_DIR}/html_1_semantics/$SEMANTIC.json" $EXTRA_ARGS
done

echo "All semantics done."
