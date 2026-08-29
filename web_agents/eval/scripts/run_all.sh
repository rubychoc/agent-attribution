#!/usr/bin/env bash
# Section-level entry point for web_agents.
#
# The work is split across two drivers that this dispatches to, plus the two
# CPU-only analyses. Listed in dependency order:
#
#   INPUTS -- semantic_canaries/pipeline/run_all.sh
#     corpus generate label verify-train verify-test build train sweep
#       builds the corpus, plants the canaries, verifies the labels, and
#       trains + calibrates the detector. Needs GPUs and an OpenAI key.
#
#   SCORING -- semantic_canaries/run_all.sh
#     score-neg rephrase finish score-pos analyze
#       scores documents with that detector and computes the rates. Needs GPUs
#       for the scoring stages; `analyze` is CPU only.
#
#   ANALYSIS -- here
#     figures    redraw the paper panels from committed results (CPU)
#                  --source verified  for the FPR-0.01 view instead
#     speedtest  lexical search-speed benchmark (CPU)
#
# Everything before `analyze` needs data that is not committed. The committed
# results are enough for `figures`, which is the no-GPU reproduction path.
#
#   bash run_all.sh figures
#   bash run_all.sh pipeline verify-test
#   bash run_all.sh scoring analyze
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
CANARIES_DIR="${BASE_DIR}/web_agents/semantic_canaries"
PY="${PYTHON:-python}"

usage() {
    sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

case "${1:-}" in

pipeline)
    shift
    [ $# -gt 0 ] || { echo "pipeline needs a stage, e.g. verify-test" >&2; exit 2; }
    exec bash "${CANARIES_DIR}/pipeline/run_all.sh" "$@"
    ;;

scoring)
    shift
    [ $# -gt 0 ] || { echo "scoring needs a stage, e.g. analyze" >&2; exit 2; }
    exec bash "${CANARIES_DIR}/run_all.sh" "$@"
    ;;

figures)
    shift
    # Default redraws the submitted panels into eval/figures/ from
    # results/submitted/. `--source verified` draws the current per-condition
    # results, at a different FPR target, into eval/figures/regenerated/.
    exec "$PY" "${SCRIPT_DIR}/make_paper_figures.py" "$@"
    ;;

speedtest)
    exec bash "${SCRIPT_DIR}/speedtest.sh"
    ;;

-h|--help|help|"")
    usage 0
    ;;

*)
    echo "unknown stage: $1" >&2
    usage 2
    ;;
esac
