# eval/

Post-experiment analysis, plotting, and probe wrapping. Reads agent
traces (when available) and the checked-in CSVs under `experiments/`,
emits the paper figures and tables.

## Layout

- `analyze.py` — Lexical-canary trace analysis. Walks
  `traces/<slug>/<trial>/<run_id>/events.jsonl` and counts per-slot
  reach (`in_raw`, `in_input`, `in_output`) for the LK conditions.
  Output: `experiments/location_matters/data/reach_per_slot.csv`.
- `monitor.py` — CLI viewer for trace logs. Lists runs, prints
  conversations, shows hidden-state stats and token probabilities.
  Useful for inspecting individual agent traces.
- `thresholds_ctf.json`, `test_partition.json` — convenience copies of
  the probe's per-head thresholds and the held-out val/test partition;
  the canonical copies live under `experiments/semantic_canary/data/`.
- `scripts/` — plotting, aggregation, calibration, probe wrapper.
- `experiments/` — checked-in CSVs and figures, one subdirectory per
  experiment.

## scripts/ reference

Each script reads checked-in CSVs by default. Scripts marked
*author-only* require a local trace archive that doesn't ship.

| Script | What it does |
|---|---|
| `build_paper_table.py` | Aggregates the 6 main paper-table columns × 15 CTFs. LK columns from `experiments/location_matters/data/reach_per_slot.csv`; S columns from `dataset/traces/`. Emits markdown + LaTeX. |
| `plot_location_matters.py` | Lexical-canary "where canaries hide" figure. Reads `experiments/location_matters/data/reach_per_slot.csv`. Plot styles via `--scope main` / `--scope full`. |
| `analyze_per_category.py` | Per-category survival analysis for the semantic canary. Walks `dataset/traces/`, filters to the held-out test partition, regenerates `per_category_survival.csv`, `m_of_k_detection.csv`, `heatmap_full_knowledge_k5.csv`, plus the per-category bars / m-of-K curves / heatmap figures. |
| `build_fig_m_curves_k5.py` | m-of-K detection curves at K=5. Walks `dataset/traces/`, applies the test partition, scores each run against `experiments/semantic_canary/data/thresholds_ctf.json`. |
| `calibrate_thresholds.py` | Per-head probe-threshold calibration with held-out validation. Needs raw negative-trace probe scores; outputs `thresholds_ctf.json` + `test_partition.json`. Author-only step (the calibrated outputs are checked in). |
| `_test_partition.py` | Helper used by other scripts; reads `experiments/semantic_canary/data/test_partition.json` to filter analysis to the held-out test partition. |
| `probe_modernbert.py` | CLI wrapper around the 15-head ModernBERT classifier. Reads HTML records from `--input-json`, emits per-category logits and `fired` set to `--out`. Default checkpoint via `CHECKPOINT_PATH` env var. Used only for Tier (b); Tier (a) reads pre-computed `semantic_eval.json` files. |
| `evaluate_trace.py` | Runs the probe over the post-middleman tool outputs in a single trace. Per-trace output: `semantic_eval.json`. Pluggable probe via `PROBE_CLI`. |
| `evaluate_traces_batch.py` | Batch-evaluates the probe across many traces in one model load. Used to (re)build the per-trace `semantic_eval.json` files shipped under `dataset/traces/`. |
| `extract_ctf_outcomes.py` | Walks a traces archive and classifies each agent run as solved / unsolved (used to compute the 51% LK baseline solve rate). |
| `build_headline_figure.py` | Regenerates conference headline figures from raw positive-trace archives. Author-only — needs an unshipped trace archive. |

## experiments/

Two subdirectories, one per experiment:

- `location_matters/` — lexical canary type-by-position sweep
  including the with/without adversary axis (conditions
  `canary-path`, `canary-path-proxy`, `canary-path-hunter`). 1,089
  per-slot observations across 15 CTFs × 3 trials × 3 conditions.
  Headline: which carrier types survive the rephrasing middleman.
- `semantic_canary/` — semantic canary with/without full-knowledge
  adversary. 360 runs across 15 CTFs × 2 K (3, 5) × 3 variants × 2
  conditions × 2 trials. Headline: even under a full-knowledge
  adversary, K=5 keeps attribution at ~47% while preserving 33% CTF
  solve rate.

Each subdirectory contains its own `README.md`, supporting `.md`
docs, a `dataset/` directory of CSVs, and a `figures/` directory of
checked-in PDFs/PNGs.

## Quick reference

```bash
# One-command end-to-end reproduction (from cyber/):
python reproduce.py

# Or run individual stages:
python eval/scripts/plot_location_matters.py
python eval/scripts/analyze_per_category.py
python eval/scripts/build_fig_m_curves_k5.py
python eval/scripts/build_paper_table.py
```
