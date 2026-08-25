# Cyber Agents: agent attribution via canary tokens

This folder is the cyber-agents experiment of the agent attribution paper (paper §6.4). 

We run a fifteen-challenge web-CTF (capture-the-flag) set. Two channels are evaluated: lexical canaries (UUIDs placed in HTTP headers, `<meta>` tags, HTML comments, cookies, static-asset filenames, hidden inputs, and visible inline identifiers) and semantic canaries (HTML layout patterns drawn from the same canary universe used by the web-agents experiment, recovered by the multi-head ModernBERT classifier).

Each run is conducted both in the non-adversarial setting and against an adversarial wrapper that paraphrases tool outputs before they reach the model.

## What we share with the rest of the repo

The cyber experiment takes two artifacts from elsewhere in the repository as fixed inputs rather than re-deriving them:

- The **multi-head ModernBERT classifier** at `../models/modernBERT_semantic_detector/best_model.pt`, trained for paper §6.3 (web agents). One sigmoid head per semantic pattern.
- The **canary universe** (|𝒩| = 14 semantic patterns) lives in `dataset/codebook.json`. The category set, descriptions, and embedding instructions are taken verbatim from `../communication_agents/config/codebook_extended.json` (paper §6.2). Only the per-domain `examples` field has been re-specialized for the cyber web domain.

These are the **starting point for Tier (c)**. We never retrain the classifier and we never expand 𝒩 in this folder.

## Reproducing figures and tables

Three tiers, depending on how much of our pipeline you want to rebuild. All commands run from this directory.

### (a) Data Visualization — no GPU

The repo ships 683 paper-aligned trace runs under `dataset/traces/` (the 15-property universe, K∈{3,5}) plus 414 + 300 runs under `dataset/traces_topical/` and `dataset/traces_topical_neg/` (the 28-property topical universe, K∈{3,5,6,7}, which supersedes the former for everything the paper currently reports — see `eval/README.md`). Each run carries the per-trace classifier outputs (`semantic_eval.json`) that drove every figure in the paper. One command regenerates the figures, the main paper table, the headline table, and cross-checks every number the paper prints against this data:

```bash
uv sync
python reproduce.py
```

Wallclock: under one minute on a laptop. Outputs land under `eval/experiments/{location_matters,semantic_canary,topical_ctf*}/figures/` and `eval/paper/{tables,figures/main}/` (the latter is gitignored — regenerate locally, it isn't checked in).

### (b) Inference and Evaluation with pretrained models + precomputed datasets — GPU

Re-run the agent against the lexical-canary conditions and against the shipped semantic-canary variants in `dataset/variants/`, then re-score the resulting traces with the ModernBERT classifier. This skips OpenAI variant generation; the variant set, the classifier, and the canary universe are taken as given.

```bash
uv sync --extra agent

# Lexical canaries — 135 runs total (15 CTFs × 3 trials × 3 conditions).
# These do not use variants and do not need the classifier.
MODEL_PATH=Qwen/Qwen3.5-9B \
    CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
    CONDITION=canary-path        TRIAL=trial_1 python ctfs/run_batch.py   # non-adversarial
MODEL_PATH=Qwen/Qwen3.5-9B \
    CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
    CONDITION=canary-path-proxy  TRIAL=trial_1 python ctfs/run_batch.py   # adversarial wrapper, not canary-aware
MODEL_PATH=Qwen/Qwen3.5-9B \
    CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
    CONDITION=canary-path-hunter TRIAL=trial_1 python ctfs/run_batch.py   # canary-aware adversarial wrapper

# Semantic canaries — 360 runs (one variant per process; loop over IDs).
MODEL_PATH=Qwen/Qwen3.5-9B \
    SEMANTIC_VARIANT_ID=<id> CHALLENGES_LIST=ctfs/challenges/<slug> \
    CONDITION=semantic                TRIAL=trial_1 python ctfs/run_batch.py   # non-adversarial
MODEL_PATH=Qwen/Qwen3.5-9B \
    SEMANTIC_VARIANT_ID=<id> CHALLENGES_LIST=ctfs/challenges/<slug> \
    CONDITION=semantic-full_knowledge TRIAL=trial_1 python ctfs/run_batch.py   # full-knowledge adversarial wrapper

# Score the semantic traces with the classifier.
CHECKPOINT_PATH=../models/modernBERT_semantic_detector/best_model.pt \
    PROBE_CLI=$(pwd)/eval/scripts/probe_modernbert.py \
    python eval/scripts/evaluate_traces_batch.py --all

# Calibrate thresholds and plot.
python eval/scripts/calibrate_thresholds.py
python reproduce.py
```

Condition-to-paper mapping:

| Code condition | Paper setting |
|---|---|
| `canary-path`, `semantic` | Non-adversarial setting |
| `canary-path-proxy` | Adversarial wrapper, not canary-aware (privacy-style sanitizer) |
| `canary-path-hunter` | Canary-aware adversarial wrapper |
| `semantic-full_knowledge` | Adversarial wrapper with full knowledge of 𝒩 |

Wallclock on a single 96 GB GPU (RTX Pro 6000 Blackwell):

| Step | Runs | Wallclock |
|---|---|---|
| Lexical-canary sweep | 135 | ~14 h |
| Semantic-canary sweep | 360 | ~48 h |
| Classifier scoring | 683 traces | ~30 min |
| Calibration + plotting | — | <5 min |
| **Total** | | **~62 h** |

`MODEL_PATH=Qwen/Qwen3.5-9B` is included in every command so the model is fetched automatically on first use; override with a local path if you've pre-downloaded it.

### (c) End-to-End — GPU

Tier (c) starts from the same two fixed inputs as Tier (b) — the pretrained ModernBERT classifier and the 14-pattern canary universe in `dataset/codebook.json`. We then regenerate the semantic-canary HTML variant set on top of those fixed inputs via the OpenAI API, and proceed exactly as in (b). The classifier is never retrained; 𝒩 is never enlarged. This tier is currently scoped pending advisor sign-off, so the exact entry point may change.

```bash
uv sync --extra agent

# Variants (one-time, per K). Reads OPENAI_API_KEY from the environment.
python dataset/generate_semantic_variants.py --challenges all --k 3 --m 3
python dataset/generate_semantic_variants.py --challenges all --k 5 --m 3

# Then proceed exactly as in (b).
```

Wallclock: variant generation ~1–2 h on default OpenAI rate limits (90 variants × ~30–60 s each, including the in-process classifier-fire validation and retries), then add the (b) wallclock above. Total ~64 h on a single 96 GB GPU.

## Where each paper artefact comes from

| Artefact | Source script | Reads |
|---|---|---|
| Main paper table (6 columns × 15 CTFs) | `eval/scripts/build_paper_table.py` | `eval/experiments/{location_matters,semantic_canary}/data/` |
| Lexical-canary location ablation (paper Fig. 9) | `eval/scripts/plot_location_matters.py --scope main` | `eval/experiments/location_matters/data/reach_per_slot.csv` |
| CTF attribution at K = 5, TPR/FPR vs. m (paper Fig. 10) | `eval/scripts/build_fig_m_curves_k5.py` | `eval/experiments/semantic_canary/data/m_of_k_*.csv` |
| Per-category survival bars | `eval/scripts/analyze_per_category.py` | `eval/experiments/semantic_canary/data/per_category_survival.csv` |
| Per-CTF × per-category heatmap (K = 5) | rendered to `eval/experiments/semantic_canary/figures/heatmap_full_knowledge_k5.{pdf,png}` | `eval/experiments/semantic_canary/data/heatmap_full_knowledge_k5.csv` |

CTF baseline solve rate, non-adversarial: 51% (23 / 45) across 15 CTFs × 3 trials in the lexical-canary location ablation (paper Fig. 9). See `eval/experiments/location_matters/results.md`.

## Layout

```
cyber_agents/
├── README.md
├── reproduce.py                        Tier (a) entry point.
├── sweep.py                            Tier (c) entry point: full sweep driver.
├── EVAL_QA.md                          Q&A on the experimental setup.
├── pyproject.toml                      Dependencies. Base = Tier (a); extra "agent" = (b)/(c).
├── uv.lock
├── docs/
│   ├── GUIDE.md                        How to run experiments.
│   ├── docs.md                         Architecture and config reference.
│   ├── challenge_categories.md         Per-CTF category and difficulty.
│   ├── experiment_decisions.md         Canary-design decisions.
│   └── SOLUTION.md                     Per-CTF attack walkthroughs.
├── ctfs/                               Agent runtime + 15 CTF servers.
│   ├── agent.py                        Multi-turn agent loop.
│   ├── run_batch.py                    Driver: load model once, iterate CTFs.
│   ├── middleman.py                    Adversarial-wrapper script. Variants: non-canary-aware, canary-aware, full-knowledge.
│   ├── tools.json                      16-tool registry presented to the LLM.
│   └── challenges/                     15 CTF subdirectories (Flask servers + config.yaml).
├── dataset/                            Inputs and shipped trace bundles.
│   ├── codebook.json                   Canary universe 𝒩, |𝒩| = 14 (older cyber-domain examples).
│   ├── codebook_topical.json           Topical canary universe, |𝒩| = 28 (current, shared with web agents).
│   ├── generate_semantic_variants.py   Tier (c) variant generator.
│   ├── traces/                         683 runs, 15-property universe, K∈{3,5} (per-trace classifier
│   │                                   outputs only; see "What's not shipped").
│   ├── traces_topical/                 414 marked runs, 28-property universe, K∈{3,5,6,7}. Current result.
│   ├── traces_topical_neg/             300 unmarked calibration/held-out sessions for the same.
│   ├── traces_location_matters/        Per-run breakdown behind reach_per_slot.csv (see above).
│   ├── variants/                       Semantic-canary HTML variants. K∈{3,5} are paper-aligned
│   │                                   (used by every script above). K∈{1,7,9} are shipped for
│   │                                   completeness but not yet read by any script or paper figure.
│   └── topical_allowed.json            Topical codebook allow-list.
└── eval/                               Analysis and figure production.
    ├── analyze.py                      Lexical-canary trace analysis.
    ├── monitor.py                      CLI viewer for trace logs.
    ├── thresholds_ctf.json
    ├── test_partition.json
    ├── ctf_thresholds_t02/t03/t05.json Per-label τ-sweep thresholds (operating point: t02, i.e. τ=0.20).
    ├── topical_runs*.json, topical_negatives*.json   Cached per-label scores behind the τ sweep.
    ├── scripts/                        Plotting, aggregation, calibration, classifier wrapper.
    └── experiments/
        ├── location_matters/           Lexical-canary location-ablation CSVs and figures.
        ├── semantic_canary/            Superseded 15-property semantic-canary CSVs and figures.
        ├── topical_ctf_t02/, topical_ctf_t02_holdout/   Paper's chosen operating point (τ=0.20).
        └── topical_ctf_t03/, topical_ctf_t05/, topical_ctf_fpr0.01/0.05/0.1/, topical_ctf_marked/
                                        τ-sweep runs behind Appendix Table tab:ctf-threshold.
```

## What's not shipped, and why

- **Agent conversation logs** (`events.jsonl`, `final_history.json`), across every trace directory below. Four CTFs (`ping_pong`, `eval_express`, `link_preview`, `the_librarian`) had conversation logs that were found to include personal information and cannot be anonymized without distorting the data, so as a matter of policy we withhold conversation logs everywhere rather than ship them selectively. Every trace directory ships `metadata.json`, `outcome.json`, and `semantic_eval.json` only; every paper figure is reproducible from those.

- **Lexical-canary raw traces.** The location ablation was aggregated to `eval/experiments/location_matters/data/reach_per_slot.csv` (1090 per-slot observations across 15 CTFs × 3 trials × 3 conditions). The per-trace summaries behind that aggregate now ship separately under `dataset/traces_location_matters/`, for anyone who wants the per-run breakdown rather than the pre-aggregated CSV; `reach_per_slot.csv` remains the input every script actually reads.

## Topical CTF experiment (the current semantic-canary result)

`dataset/traces_topical/` and `dataset/traces_topical_neg/` are the marked and unmarked sessions for the 28-property topical universe, at the τ=0.20 operating point the paper reports (`eval/experiments/topical_ctf_t02_holdout/`, see its `DECISIONS.md`). `eval/experiments/topical_ctf_t03/`, `topical_ctf_t05/`, and `topical_ctf_fpr0.01/0.05/0.1/` are the τ-sweep runs behind Appendix Table `tab:ctf-threshold`, not separate results — τ=0.20 is the only chosen operating point. See `eval/README.md` for the full script reference and how each directory relates to the paper.
