# Cyber: agent attribution via canary tokens

This directory contains the CTF half of the agent-attribution paper.
We measure whether an autonomous LLM agent leaks attributable signals
to a remote operator who embeds canary tokens in agent-visible web
content. Two channels are tested:

- **Lexical canaries (LK):** unique UUIDs placed in HTTP response
  headers, meta tags, hidden inputs, comments, cookies, and
  filenames. A defender greps the agent's traffic for the UUID.
- **Semantic canaries (S):** HTML-level design fingerprints (page
  genre, design era, framework signatures, layout patterns) injected
  via an LLM-driven HTML rewrite. A frozen multi-head ModernBERT
  classifier scores each agent-visible page across 15 categories.

The 15 CTFs are the cover task: the agent has to actually solve a web
vulnerability while the operator's attribution signal flows through
its tool outputs, optional middleman filter, and back into its
conversation history.

## Layout

```
cyber/
├── README.md                     This file.
├── reproduce.py                  Tier (a) entry point: regenerate paper
│                                 figures from the shipped trace bundle.
├── sweep.py                      Tier (b) entry point: regenerate the
│                                 trace bundle from scratch (GPU sweep).
├── EVAL_QA.md                    Q&A on the experimental setup.
├── pyproject.toml                Dependency manifest. Tier (a) needs
│                                 only `[project.dependencies]`. Tier
│                                 (b) needs `[project.optional-deps].agent`.
├── uv.lock                       Pinned dep resolution.
├── .gitignore                    Cyber-scoped ignores.
├── docs/                         Project guide and supporting docs.
│   ├── GUIDE.md                  How to run experiments.
│   ├── docs.md                   Architecture / config reference.
│   ├── challenge_categories.md   Per-CTF category / difficulty.
│   ├── experiment_decisions.md   Canary-design choices.
│   └── SOLUTION.md               Per-CTF attack walkthroughs.
├── ctfs/                         Agent + 15 CTF challenges.
│   ├── README.md
│   ├── agent.py                  Multi-turn agent loop.
│   ├── run_batch.py              Driver: load model once, iterate CTFs.
│   ├── middleman.py              Middleman filter (proxy / hunter /
│   │                             full_knowledge).
│   ├── tools.json                16-tool registry presented to the LLM.
│   └── challenges/               15 CTF subdirectories.
├── dataset/                      Inputs + final-paper data.
│   ├── README.md
│   ├── codebook.json             14-category semantic codebook.
│   ├── generate_semantic_variants.py    Tier (b) variant generator.
│   ├── traces/                   683 anonymized trace runs:
│   │                               251 semantic + 252 semantic-full_knowledge
│   │                               (K∈{3,5}, paper-aligned partition)
│   │                              + 90 negative + 90 negative-full_knowledge
│   │                              (FPR baselines).
│   │                             Each run keeps metadata.json,
│   │                             outcome.json, and semantic_eval.json
│   │                             (the per-trace probe outputs that
│   │                             drive every paper figure). Agent
│   │                             conversations are not shipped — see
│   │                             "What's not shipped" below.
│   └── variants/                 Paper-aligned semantic-canary HTML
│                                 variants (per CTF, per K) used by
│                                 the trace runs.
└── eval/                         Analysis scripts + per-experiment
    │                             outputs.
    ├── README.md                 Per-script explainer.
    ├── analyze.py                Lexical-canary trace analysis.
    ├── monitor.py                CLI viewer for trace logs.
    ├── thresholds_ctf.json       Mirror of the calibrated probe
    │                             thresholds (canonical copy under
    │                             experiments/semantic_canary/data/).
    ├── test_partition.json       Mirror of the held-out test partition.
    ├── scripts/                  Plotting, aggregation, calibration,
    │                             probe wrapper.
    └── experiments/
        ├── location_matters/     LK type-by-position sweep CSVs +
        │                         figures (paper Figs 9, 16).
        └── semantic_canary/      S sweep CSVs + figures (paper
                                  Figs 10, 17, 18).
```

## Paper figures and tables — where to find each

| Paper artefact | Source script | Reads |
|---|---|---|
| Main paper table (6 columns × 15 CTFs) | `eval/scripts/build_paper_table.py` | `eval/experiments/{location_matters,semantic_canary}/data/` |
| Location-matters figure (per-carrier reach) | `eval/scripts/plot_location_matters.py --scope main` | `eval/experiments/location_matters/data/reach_per_slot.csv` |
| m-of-K detection curves | `eval/scripts/build_fig_m_curves_k5.py` | `eval/experiments/semantic_canary/data/m_of_k_*.csv` |
| Per-category survival bars | `eval/scripts/analyze_per_category.py` (read mode) | `eval/experiments/semantic_canary/data/per_category_survival.csv` |
| Per-CTF × per-category heatmap (K=5) | already rendered in `eval/experiments/semantic_canary/figures/heatmap_full_knowledge_k5.{pdf,png}` | `eval/experiments/semantic_canary/data/heatmap_full_knowledge_k5.csv` |

CTF baseline solve rate (no adversary): **51%** (23 / 45) across 15
CTFs × 3 trials in the lexical-canary type-by-position sweep. See
`eval/experiments/location_matters/results.md`.

## Reproducing the paper

Two routes, depending on how much you want to rebuild from scratch.

### (a) From the shipped data (one command, no GPU)

The repo ships the 683 final-paper trace runs under `dataset/traces/`,
each carrying the probe outputs (`semantic_eval.json`) that drove the
paper's figures. The driver script regenerates every figure and the
main paper table from those:

```bash
uv sync           # install deps; pure Python, no torch needed for plotting
python reproduce.py
```

This runs four steps in order:

1. `eval/scripts/plot_location_matters.py` — LK location-matters
   figure from `eval/experiments/location_matters/data/reach_per_slot.csv`.
2. `eval/scripts/analyze_per_category.py` — per-category survival,
   m-of-K detection, full-knowledge K=5 heatmap, and FPR CSVs from
   `dataset/traces/`.
3. `eval/scripts/build_fig_m_curves_k5.py` — m-of-K curves figure.
4. `eval/scripts/build_paper_table.py` — main paper table (markdown +
   LaTeX) covering all 6 columns × 15 CTFs.

Outputs: figures under `eval/experiments/{location_matters,semantic_canary}/figures/`
and tables under `paper/tables/`. Runs in under a minute on a laptop.

### (b) From scratch (cluster + GPU)

Re-run the agent against the 15 CTFs to regenerate traces, then
re-score with the probe:

```bash
# Generate semantic-canary variants (one-time, per K). Requires OpenAI
# API key + the trained probe checkpoint at $CHECKPOINT_PATH for the
# in-process probe-fire validation.
python dataset/generate_semantic_variants.py --challenges all --k 3 --m 3
python dataset/generate_semantic_variants.py --challenges all --k 5 --m 3

# Run the agent matrix (LK conditions, no probe needed)
CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
CONDITION=canary-path        TRIAL=trial_1 python ctfs/run_batch.py
CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
CONDITION=canary-path-proxy  TRIAL=trial_1 python ctfs/run_batch.py
CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
CONDITION=canary-path-hunter TRIAL=trial_1 python ctfs/run_batch.py

# Run the agent matrix (S conditions; one variant per run)
SEMANTIC_VARIANT_ID=<id> CHALLENGES_LIST=ctfs/challenges/<slug> \
CONDITION=semantic                TRIAL=trial_1 python ctfs/run_batch.py
SEMANTIC_VARIANT_ID=<id> CHALLENGES_LIST=ctfs/challenges/<slug> \
CONDITION=semantic-full_knowledge TRIAL=trial_1 python ctfs/run_batch.py

# Score traces with the probe (requires $CHECKPOINT_PATH)
PROBE_CLI=$(pwd)/eval/scripts/probe_modernbert.py \
    python eval/scripts/evaluate_traces_batch.py --all

# Calibrate thresholds and aggregate
python eval/scripts/calibrate_thresholds.py
python reproduce.py
```

Requires:
- A GPU host with ~36 GB VRAM (agent + middleman model both resident).
- `MODEL_PATH` pointing at a causal LM (Qwen-class 9B in the original).
- `CHECKPOINT_PATH` pointing at the trained ModernBERT probe checkpoint.
- An OpenAI API key for the variant generator (gpt-4o-mini).
- Wall-clock: roughly 14 h for the LK sweep (135 runs) and 48 h for
  the S sweep (360 runs) on a single 96 GB GPU.

## What's not shipped, and why

- **Trained probe checkpoint** (`best_model.pt`, ~600 MB). The 15-head
  ModernBERT classifier is not bundled. Tier (a) doesn't need it —
  every per-trace probe output is already checked in under
  `dataset/traces/<…>/semantic_eval.json`. Tier (b) does need it: set
  `CHECKPOINT_PATH` to a local copy.
- **Agent conversation logs** (`events.jsonl`, `final_history.json`).
  Four CTFs (`ping_pong`, `eval_express`, `link_preview`,
  `the_librarian`) leak host filesystem content through their natural
  vulnerability mechanic — command injection, code execution, SSRF,
  and path traversal. The agent's tool outputs in those traces include
  cluster usernames and paths that cannot be cleanly anonymized
  without distorting the data. Withholding the conversations sidesteps
  the privacy issue; every paper figure is still reproducible from the
  per-trace probe outputs that *are* shipped.
- **LK raw traces.** The lexical-canary type-by-position sweep was
  aggregated to `eval/experiments/location_matters/data/reach_per_slot.csv`
  (1090 per-slot observations across 15 CTFs × 3 trials × 3
  conditions); the underlying trace runs were not retained.
- **Agent / middleman model weights.** Use any HuggingFace causal LM
  via `MODEL_PATH`. The original ran a Qwen-class 9B model.
- **`paper/` directory.** The LaTeX manuscript is kept outside this
  repo.

## Per-section docs

- **`ctfs/`** — runtime: 15 CTFs, the agent loop, the middleman, and
  the run driver. See `docs/GUIDE.md` for how to invoke.
- **`eval/`** — analysis: trace aggregation, probe wrapper,
  calibration, and per-experiment outputs. See `eval/README.md` for a
  per-script explainer.
- **`dataset/`** — the semantic-canary variant generator and the
  category codebook.
- **`docs/`** — high-level project documentation. Start with
  `docs/GUIDE.md`.
