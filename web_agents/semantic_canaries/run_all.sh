#!/usr/bin/env bash
# End-to-end driver for the topical-canary experiment.
#
#   bash run_all.sh score-neg     # 10 GPU jobs over the 20 corpus shards
#   bash run_all.sh rephrase      # both adversaries over all 5 k-files (API)
#   bash run_all.sh score-pos     # 15 files: 5 k x {clean, none, partial}
#   bash run_all.sh analyze       # TPR/FPR + figures, CPU only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/lenga/ruby_proj/.venv/bin/python
DATA=/groups/yisroel_dtgroup/Users/rubencho/eyal_new_model
CORPUS=/groups/yisroel_dtgroup/Users/rubencho/html_expanded_dataset/corpus
REPHRASED=/groups/yisroel_dtgroup/Users/lenga/topical_canaries/rephrased
SCORES="$HERE/scores"
FIGURES="$HERE/../eval/figures"   # every figure in this section lives here
RESULTS="$HERE/results"
KS=(3 5 7 9 11)

cd "$HERE"

# No braces in the :? message: bash ends the word at the first '}', so a usage
# string containing one leaves a stray '}' glued to the expansion and nothing
# below ever matches.
case "${1:?usage: run_all.sh score-neg | rephrase | finish | score-pos | analyze}" in

score-neg)
    # Two corpus shards per job; each job writes its own .npy.
    mkdir -p "$SCORES"
    for i in $(seq 0 9); do
        a=$(printf "chunk_%06d.jsonl" $((i * 2)))
        b=$(printf "chunk_%06d.jsonl" $((i * 2 + 1)))
        sbatch --partition rtx6000 --qos yisroel --gres=gpu:rtx_6000:1 --nodes 1 \
               --mem 80G --time 8:00:00 --job-name "topical-neg-$i" \
               --output "$HERE/logs/slurm-topical-neg-$i-%J.out" \
               --wrap "$PY score_docs.py $CORPUS/$a $CORPUS/$b --out $SCORES/neg.$i"
    done
    ;;

rephrase)
    # API-bound, so run all ten (adversary x k) at once. Concurrency is per
    # process; 10 x 12 = 120 requests in flight, which stays under the
    # gpt-4o-mini token-per-minute ceiling. Each process resumes by document
    # id, so re-running after a rate-limit stall is free.
    for adv in none partial; do
        mkdir -p "$REPHRASED/$adv"
        for k in "${KS[@]}"; do
            $PY paraphrase_html.py --adversary "$adv" --concurrency 12 \
                --input  "$DATA/${k}_semantics.json" \
                --output "$REPHRASED/$adv/${k}_semantics.json" \
                > "$HERE/logs/rephrase-$adv-k$k.log" 2>&1 &
        done
    done
    wait
    echo "rephrasing done; empty-html counts:"
    grep -h "documents ->" "$HERE"/logs/rephrase-*.log
    ;;

finish)
    # Everything after rephrasing, so a tmux session can carry it unattended.
    # sbatch directly rather than via MCP because nothing is watching this.
    $PY strip_fences.py "$REPHRASED"/none/*.json "$REPHRASED"/partial/*.json

    sbatch --wait --partition rtx6000 --qos yisroel --gres=gpu:rtx_6000:1 \
           --nodes 1 --mem 80G --time 8:00:00 --job-name topical-pos-adv \
           --output "$HERE/logs/slurm-topical-pos-adv-%J.out" \
           --wrap "cd $HERE && for k in ${KS[*]}; do for adv in none partial; do \
                     $PY score_docs.py $REPHRASED/\$adv/\${k}_semantics.json \
                       --out $SCORES/pos.\$adv.k\$k; done; done"

    bash "$0" analyze verified
    ;;

score-pos)
    mkdir -p "$SCORES"
    for k in "${KS[@]}"; do
        $PY score_docs.py "$DATA/${k}_semantics.json" --out "$SCORES/pos.clean.k$k"
        for adv in none partial; do
            $PY score_docs.py "$REPHRASED/$adv/${k}_semantics.json" \
                --out "$SCORES/pos.$adv.k$k"
        done
    done
    ;;

analyze)
    BIN=${2:-verified}   # verified | file
    $PY merge_negatives.py --scores "$SCORES" --out "$SCORES/neg"
    for cond in clean none partial; do
        pos=(); src=()
        for k in "${KS[@]}"; do
            pos+=("$SCORES/pos.$cond.k$k")
            src+=("$DATA/${k}_semantics.json")
        done
        $PY compute_tpr_fpr.py \
            --pos-scores "${pos[@]}" \
            --pos-source "${src[@]}" \
            --neg-scores "$SCORES/neg" \
            --bin-by "$BIN" \
            --condition "$cond" \
            --out-dir "$RESULTS/$BIN/$cond"
        $PY plot_curves.py --results "$RESULTS/$BIN/$cond" \
            --out "$FIGURES/$BIN-$cond"
    done
    ;;

*)
    echo "unknown stage: $1" >&2
    exit 1
    ;;
esac
