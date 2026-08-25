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
- `scripts/` — plotting, aggregation, calibration, probe wrapper, split
  into `topical/` and `shared/` by which pipeline they belong to (see
  below).
- `experiments/` — checked-in CSVs and figures, one subdirectory per
  experiment.

## scripts/ reference

Each script reads checked-in CSVs by default.

- **`scripts/topical/`** — the 28-property universe, K∈{3,5,6,7}. Every cyber semantic-canary number and figure currently in the paper comes from this pipeline.
- **`scripts/shared/`** — the lexical-canary location figure and a generic solve/unsolved classifier, neither specific to the semantic universe.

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
| **shared/** | |
| `plot_location_matters.py` | Lexical-canary "where canaries hide" figure. Reads `experiments/location_matters/data/reach_per_slot.csv`. Plot styles via `--scope main` / `--scope full`. |
| `extract_ctf_outcomes.py` | Walks a traces archive and classifies each agent run as solved / unsolved (used to compute the 51% LK baseline solve rate). |

## experiments/

- `location_matters/` — lexical canary type-by-position sweep
  including the with/without adversary axis (conditions
  `canary-path`, `canary-path-proxy`, `canary-path-hunter`). 1,089
  per-slot observations across 15 CTFs × 3 trials × 3 conditions.
  Headline: which carrier types survive the rephrasing middleman.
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

# Topical run (what the paper's semantic cyber results come from):
python eval/scripts/topical/topical_tpr_fpr.py --runs eval/topical_runs_t02.json \
    --negatives eval/topical_negatives_t02.json --holdout eval/ctf_holdout.json \
    --out-dir eval/experiments/topical_ctf_t02_holdout
python eval/scripts/topical/check_paper_claims_t02.py
```
