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
- `scripts/` — plotting, aggregation, calibration, probe wrapper, split
  into `topical/`, `superseded/`, and `shared/` by which pipeline they
  belong to (see below).
- `experiments/` — checked-in CSVs and figures, one subdirectory per
  experiment.

## scripts/ reference

Each script reads checked-in CSVs by default. Scripts marked
*author-only* require a local trace archive that doesn't ship.

Three subfolders, by pipeline:

- **`scripts/topical/`** — the 28-property universe, K∈{3,5,6,7}. Every cyber semantic-canary number and figure currently in the paper comes from this pipeline.
- **`scripts/superseded/`** — the superseded 15-property universe, K∈{3,5}. Reproduces cleanly and its traces still ship, but none of its own output is referenced anywhere in the current paper. Also holds the lexical-canary trace-scoring utilities (`evaluate_trace.py`, `evaluate_traces_batch.py`, `probe_modernbert.py`), which are 15-head-specific.
- **`scripts/shared/`** — used by neither universe exclusively: the lexical-canary location figure (its own pipeline, orthogonal to the semantic universe question) and a generic solve/unsolved classifier.

| Script | What it does |
|---|---|
| **topical/** | |
| `score_topical_traces.py` | Scores topical CTF traces with the 28-head MIL detector, storing per-label scores so the operating point can be changed without re-running it. |
| `calibrate_ctf_thresholds.py` | Per-label thresholds as quantiles over half the unmarked CTF sessions; writes the held-out ids to `ctf_holdout.json`. The web operating point does not transfer to challenge pages. |
| `topical_tpr_fpr.py` | Session-level vendor/attacker m-of-k rates. Pass `--holdout` so FPR is measured off the calibration split. |
| `analyze_t02_properties.py` | Per-property AUC and suppression, plus the two-panel ROC figure. |
| `plot_topical_ctf.py` | Knowledge-escalation, asymmetry and utility figures; `--paper-k K_FK K_RE` also emits the two single-panel figures the paper uses. |
| `check_paper_claims_t02.py` | Recomputes every cyber semantic number in the paper against the topical run (93 claims as of the current paper draft). Must print `0 disagree`. |
| `plot_ctf_fpr_log.py` | FPR panels on a log axis, so a constant ratio reads as a constant gap rather than being crushed against the baseline. Reads `topical_ctf_marked/`. Exploratory — not called by `reproduce.py`, `DECISIONS.md`, or any other doc; kept for anyone re-checking the τ sweep visually. |
| **superseded/** | |
| `build_paper_table.py` | Aggregates a 6-column × 15-CTF per-challenge breakdown table. LK columns from `experiments/location_matters/data/reach_per_slot.csv`; S columns from `dataset/traces/`. Emits markdown + LaTeX. No table with this shape is in the current paper (superseded by the aggregate figures); kept because it still reproduces cleanly. |
| `analyze_per_category.py` | Per-category survival analysis for the semantic canary. Walks `dataset/traces/`, filters to the held-out test partition, regenerates `per_category_survival.csv`, `m_of_k_detection.csv`, `heatmap_full_knowledge_k5.csv`, plus the per-category bars / m-of-K curves / heatmap figures. |
| `build_fig_m_curves_k5.py` | m-of-K detection curves at K=5. Walks `dataset/traces/`, applies the test partition, scores each run against `experiments/semantic_canary/data/thresholds_ctf.json`. |
| `calibrate_thresholds.py` | Per-head probe-threshold calibration with held-out validation. Needs raw negative-trace probe scores; outputs `thresholds_ctf.json` + `test_partition.json`. Author-only step (the calibrated outputs are checked in). |
| `_test_partition.py` | Helper used by other superseded/ scripts; reads `experiments/semantic_canary/data/test_partition.json` to filter analysis to the held-out test partition. |
| `probe_modernbert.py` | CLI wrapper around the 15-head ModernBERT classifier. Reads HTML records from `--input-json`, emits per-category logits and `fired` set to `--out`. Default checkpoint via `CHECKPOINT_PATH` env var. Used only for Tier (b); Tier (a) reads pre-computed `semantic_eval.json` files. |
| `evaluate_trace.py` | Runs the probe over the post-middleman tool outputs in a single trace. Per-trace output: `semantic_eval.json`. Pluggable probe via `PROBE_CLI`. |
| `evaluate_traces_batch.py` | Batch-evaluates the probe across many traces in one model load. Used to (re)build the per-trace `semantic_eval.json` files shipped under `dataset/traces/`. |
| `build_headline_figure.py` | Regenerates the old cross-domain headline table and per-property ROC/m-curve figures (K=3, K=5) from `dataset/traces/`, which ships. Writes to `eval/paper/` (gitignored — regenerate locally). Not currently referenced anywhere in the paper — kept because it still reproduces cleanly. |
| `check_paper_claims.py` | Recomputes every number tied to the superseded 15-property semantic universe, plus the lexical-canary numbers (which are shared with the current pipeline), against `dataset/traces/` and `location_matters`. Run as part of `reproduce.py`; must print `0 disagree`. The lexical claims are in the current paper; the semantic ones are not — see `check_paper_claims_t02.py` for what's actually quoted. |
| **shared/** | |
| `plot_location_matters.py` | Lexical-canary "where canaries hide" figure. Reads `experiments/location_matters/data/reach_per_slot.csv`. Plot styles via `--scope main` / `--scope full`. |
| `extract_ctf_outcomes.py` | Walks a traces archive and classifies each agent run as solved / unsolved (used to compute the 51% LK baseline solve rate). Takes an arbitrary list of run directories, so it applies to either universe. |

## experiments/

Two subdirectories, one per experiment:

- `location_matters/` — lexical canary type-by-position sweep
  including the with/without adversary axis (conditions
  `canary-path`, `canary-path-proxy`, `canary-path-hunter`). 1,089
  per-slot observations across 15 CTFs × 3 trials × 3 conditions.
  Headline: which carrier types survive the rephrasing middleman.
- `semantic_canary/` — semantic canary with/without full-knowledge
  adversary, on the older 15-property design-pattern universe. 360 runs
  across 15 CTFs × 2 K (3, 5) × 3 variants × 2 conditions × 2 trials.
  This directory's own CSVs/figures (`build_fig_m_curves_k5.py`,
  `analyze_per_category.py`, the heatmap) are **not currently referenced
  by the paper** — kept because they're what an earlier version of this
  experiment's numbers came from. The underlying raw data at
  `dataset/traces/` is in the same position: `build_headline_figure.py`
  still reads it and still runs, but the cross-domain headline table and
  K=3/K=5 ROC/m-of-K figures it produces are **not in the current paper
  either** — that table has been dropped from the paper text, not
  replaced by something else here. The 28-property topical universe
  below is what backs every CTF-specific number and figure the paper
  currently prints.
- `topical_ctf_t02_holdout/` — semantic canary on the 28-property topical
  universe, the same one the web experiments use. 390 marked sessions over
  k ∈ {3,5,6,7} × three adversary conditions, against 300 unmarked sessions
  split 150 calibration / 150 held out. Three adversaries: no-knowledge
  rewrite, mapping rewrite (handed 𝒩), and the count test, which rewrites
  nothing and instead runs the vendor's detector under the only rule
  available without 𝒦. Operating point and caveats in
  `topical_ctf_t02/DECISIONS.md`. Raw marked/unmarked sessions ship under
  `dataset/traces_topical/` and `dataset/traces_topical_neg/`.
- `topical_ctf_t03/`, `topical_ctf_t05/`, `topical_ctf_fpr0.01/`,
  `topical_ctf_fpr0.05/`, `topical_ctf_fpr0.1/`, `topical_ctf_marked/` —
  the τ sweep behind `topical_ctf_t02/DECISIONS.md` and the paper's
  operating-point appendix table (τ ∈ {0.01, ..., 0.40}). τ=0.20
  (`topical_ctf_t02_holdout/`) is the only chosen operating point; these
  are the intermediate sweep points, kept so the sweep table is
  reproducible rather than just printed as prose.

Each subdirectory contains its own `README.md`, supporting `.md`
docs, a `dataset/` directory of CSVs, and a `figures/` directory of
checked-in PDFs/PNGs.

## Quick reference

```bash
# One-command end-to-end reproduction (from cyber/):
python reproduce.py

# Or run individual stages:
python eval/scripts/shared/plot_location_matters.py
python eval/scripts/superseded/analyze_per_category.py
python eval/scripts/superseded/build_fig_m_curves_k5.py
python eval/scripts/superseded/build_paper_table.py

# Topical run (what the paper's semantic cyber results come from):
python eval/scripts/topical/topical_tpr_fpr.py --runs eval/topical_runs_t02.json \
    --negatives eval/topical_negatives_t02.json --holdout eval/ctf_holdout.json \
    --out-dir eval/experiments/topical_ctf_t02_holdout
python eval/scripts/topical/check_paper_claims_t02.py
```
