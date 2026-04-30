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
├── EVAL_QA.md                    Q&A on the experimental setup.
├── pyproject.toml                Dependency manifest (uv-managed).
├── .gitignore                    Cyber-scoped ignores.
├── docs/                         Project guide and supporting docs.
│   ├── GUIDE.md                  How to run experiments.
│   ├── docs.md                   Architecture and configuration reference.
│   ├── challenge_categories.md   Per-CTF category / difficulty table.
│   ├── experiment_decisions.md   Canary-design choices.
│   └── SOLUTION.md               Per-CTF attack walkthroughs.
├── dataset/
│   ├── codebook.json                    14-category semantic codebook.
│   └── generate_semantic_variants.py    Variant generator (per CTF, K, slot).
├── ctfs/
│   ├── agent.py                  Multi-turn agent loop.
│   ├── run_batch.py              Driver: load model once, iterate CTFs.
│   ├── middleman.py              Middleman LLM filter (proxy / hunter / full_knowledge).
│   ├── tools.json                16-tool registry presented to the LLM.
│   └── challenges/               15 CTF subdirectories (server.py + config.yaml).
└── eval/
    ├── README.md                 Per-script explainer.
    ├── analyze.py                Lexical-canary trace analysis.
    ├── monitor.py                CLI viewer for trace logs.
    ├── thresholds_ctf.json       Mirror of the calibrated probe thresholds.
    ├── test_partition.json       Mirror of the held-out test partition.
    ├── scripts/                  Plotting, aggregation, calibration, probe wrapper.
    └── experiments/
        ├── location_matters/     LK type-by-position sweep + with/without adversary.
        └── semantic_canary/      S sweep with/without full-knowledge adversary.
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

## Reproducibility ladder

Three tiers, in increasing effort:

**Tier 1 — Plots from CSVs (anywhere with Python).** All paper-cited
CSVs are checked in under `eval/experiments/{location_matters,semantic_canary}/data/`.
Run any plotting script in `eval/scripts/` to regenerate every paper
figure from those CSVs. No GPU, no traces, no model weights required.

```bash
uv sync                                                   # install deps
python eval/scripts/plot_location_matters.py              # location-matters figures
python eval/scripts/build_fig_m_curves_k5.py              # m-of-K curves
python eval/scripts/analyze_per_category.py               # per-category bars
python eval/scripts/build_paper_table.py                  # main paper table
```

**Tier 2 — Aggregate from a traces archive (cluster, no model load).**
Given a directory of agent traces (one subdirectory per run, each
with `metadata.json`, `events.jsonl`, `final_history.json`), score
each trace with the probe and re-emit the CSVs:

```bash
PROBE_CLI=$(pwd)/eval/scripts/probe_modernbert.py \
    python eval/scripts/evaluate_traces_batch.py --all
python eval/scripts/calibrate_thresholds.py
python eval/scripts/analyze_per_category.py --regenerate
```

This requires the trained probe checkpoint (set `CHECKPOINT_PATH`)
and a local trace archive. Neither ships with this repo.

**Tier 3 — From scratch (cluster + GPU).** Re-run the agent against
the 15 CTFs to regenerate traces:

```bash
# Generate semantic-canary variants (one-time, per K)
python dataset/generate_semantic_variants.py --challenges all --k 3 --m 3
python dataset/generate_semantic_variants.py --challenges all --k 5 --m 3

# Run the agent matrix (LK conditions)
CONDITION=canary-path        python ctfs/run_batch.py
CONDITION=canary-path-proxy  python ctfs/run_batch.py
CONDITION=canary-path-hunter python ctfs/run_batch.py

# Run the agent matrix (S conditions)
SEMANTIC_VARIANT_ID=<id> CONDITION=semantic                python ctfs/run_batch.py
SEMANTIC_VARIANT_ID=<id> CONDITION=semantic-full_knowledge python ctfs/run_batch.py
```

Requires:
- A GPU host with ~36 GB VRAM (agent + middleman model both resident).
- `MODEL_PATH` env var pointing at a causal LM (the original work used
  a Qwen-class 9B model).
- An OpenAI API key for the variant generator (gpt-4o-mini).

## What's not shipped

- **Trained probe checkpoint.** The 15-head ModernBERT classifier is
  not bundled. Set `CHECKPOINT_PATH` to a local copy.
- **Raw agent traces.** Trace archives can be many GB; the per-paper
  CSVs distil them.
- **Agent / middleman model weights.** Use any HuggingFace causal LM
  via `MODEL_PATH`.
- **`paper/` directory.** The LaTeX manuscript working copy is kept
  outside this repo.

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
