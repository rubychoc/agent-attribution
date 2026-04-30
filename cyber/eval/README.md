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
| `build_paper_table.py` | Aggregates the 6 main paper-table columns × 15 CTFs from `experiments/{location_matters,semantic_canary}/data/`. Emits a markdown / latex table fragment. |
| `build_headline_figure.py` | Regenerates the conference headline figures (asymmetry plot, m-curve, table viz). *Author-only*: requires raw positive-trace archive (not shipped). |
| `plot_location_matters.py` | Lexical-canary "where canaries hide" figure. Reads `experiments/location_matters/data/reach_per_slot.csv`. Five plot styles via `--scope main` / `--scope full`. |
| `analyze_per_category.py` | Per-category survival analysis for the semantic canary. *Read mode* plots from `per_category_survival.csv`; *regen mode* requires raw traces. |
| `calibrate_thresholds.py` | Per-head probe-threshold calibration with held-out validation. *Author-only*: needs raw negative-trace scores. Outputs: `thresholds_ctf.json`, `test_partition.json`. |
| `_test_partition.py` | Helper used by other scripts; partitions traces into train/test for k-fold validation. |
| `probe_modernbert.py` | CLI wrapper around the multi-head ModernBERT classifier. Reads HTML records from `--input-json`, emits per-category logits and `fired` set to `--out`. Default checkpoint via `CHECKPOINT_PATH` env var. |
| `evaluate_trace.py` | Runs the probe over the post-middleman tool outputs in a single trace. Per-trace output: `semantic_eval.json`. Pluggable probe via `PROBE_CLI`. |
| `evaluate_traces_batch.py` | Batch-evaluates the probe across many traces in one model load (~360 traces / one GPU pass). |
| `extract_ctf_outcomes.py` | Walks a traces archive and classifies each agent run as solved / unsolved (used to compute the 51% baseline solve rate). |
| `build_fig_m_curves_k5.py` | Generates the m-of-K detection curves at K=5 from `experiments/semantic_canary/data/m_of_k_*.csv`. |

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
docs, a `data/` directory of CSVs, and a `figures/` directory of
checked-in PDFs/PNGs.

## Quick reference

```bash
# Regenerate all paper figures from the checked-in CSVs:
python eval/scripts/plot_location_matters.py
python eval/scripts/build_fig_m_curves_k5.py
python eval/scripts/analyze_per_category.py
python eval/scripts/build_paper_table.py

# Inspect a single trace (when traces/ is populated):
python eval/monitor.py show <run_id>
python eval/monitor.py activations <run_id>
```
