#!/usr/bin/env bash
# Stage driver for the topical-canary INPUT pipeline: everything upstream of
# ../run_all.sh, which scores documents and computes rates.
#
#   bash run_all.sh corpus        # Common Crawl -> deduped, sharded negatives
#   bash run_all.sh generate      # plant k canaries into held-out documents (API)
#   bash run_all.sh label         # GPT-4o-mini labels the training corpus (API)
#   bash run_all.sh verify-train  # second-opinion re-check of all 28 labels (GPU)
#   bash run_all.sh verify-test   # seed-only re-check of the k-files      (GPU)
#   bash run_all.sh build         # assemble + pre-chunk the training file
#   bash run_all.sh train         # fine-tune the MIL detector             (GPU)
#   bash run_all.sh sweep         # per-class FPR threshold calibration    (GPU)
#
# The two verify stages fan out over GPUs through their own shard runners and
# are the long poles -- 28 questions per training document. Both resume: a stem
# is done when its labeled_verified/ file exists, so re-running after an
# interruption costs nothing.
#
# Paths come from paths.py / the environment, never from this file. See
# README.md for what each stage consumes and produces.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
KS=(3 5 7 9 11)
SHARDS="${SHARDS:-6}"

cd "$HERE"

# Resolve the dataset roots the same way paths.py does, so shell and Python
# stages cannot disagree about where the data lives.
eval "$($PY - <<'EOF'
import paths
print(f'DATA_DIR={paths.DATA_DIR}')
print(f'CORPUS_DIR={paths.CORPUS_DIR}')
print(f'TRAIN_DIR={paths.TRAIN_DIR}')
print(f'TEST_DIR={paths.TEST_DIR}')
print(f'CODEBOOK={paths.CODEBOOK}')
EOF
)"

case "${1:?usage: run_all.sh corpus | generate | label | verify-train | verify-test | build | train | sweep}" in

corpus)
    # ~200k pages of real HTML for the negative pool. Deduplicated against the
    # training set by exact SHA-256 of the HTML: a positive is a rewrite of a
    # corpus page, so an undetected overlap would score a marked document as a
    # negative and depress FPR.
    $PY download_corpus.py --target 200000 --workers 8
    $PY remove_corpus_overlap.py
    $PY check_corpus.py
    $PY split_corpus.py --input "$CORPUS_DIR/corpus_merged.json" \
                        --out_dir "$CORPUS_DIR/shards" --num_shards 20
    ;;

generate)
    # One file per planted k. `semantics` here is what the generator was ASKED
    # to plant; verify-test is what decides how much of it actually landed.
    for k in "${KS[@]}"; do
        $PY create_k_dataset.py \
            --input    "$TEST_DIR/neg_test.json" \
            --output   "$TEST_DIR/${k}_semantics.json" \
            --codebook "$CODEBOOK" \
            --k "$k" --max-items 1000 --workers 8
    done
    ;;

label)
    # 28 labels per document in one pass. Noisy by construction -- that noise is
    # exactly what verify-train exists to correct.
    $PY label_dataset.py --input  "$TRAIN_DIR/neg_train.json" \
                         --output "$TRAIN_DIR/labeled/neg_train_labeled.json" \
                         --codebook "$CODEBOOK" --workers 8
    $PY validate_dataset.py --data-dir "$TRAIN_DIR"
    ;;

verify-train)
    # Re-asks each label as its own question, so a confident NO can retract a
    # label the one-pass judge asserted. pretokenize first: the same large HTML
    # would otherwise be re-tokenized for each of its 28 questions.
    $PY pretokenize.py --data-dir "$TRAIN_DIR"
    $PY plan_verify_shards.py --data-dir "$TRAIN_DIR" --num-shards "$SHARDS"
    bash run_verify_sharded.sh
    $PY merge_verification_shards.py --data-dir "$TRAIN_DIR"
    ;;

verify-test)
    # Removal only: the k-files' seeds are the planted set, so a semantic can be
    # struck but never added. This is what turns planted k into verified |GT|,
    # and the two differ for most documents.
    bash run_verify_seeded_sharded.sh
    $PY merge_seeded_shards.py --require-complete
    ;;

build)
    $PY build_bert_dataset.py
    $PY chunk_bert_dataset.py --workers 8
    ;;

train)
    $PY train_modernbert_chunks.py --epochs 6
    ;;

sweep)
    $PY threshold_sweep_chunks.py
    ;;

*)
    echo "unknown stage: $1" >&2
    exit 1
    ;;
esac
