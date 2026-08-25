# Cyber Agents: agent attribution via canary tokens

This folder is the cyber-agents experiment of the agent attribution paper (paper §6.4). 

We run a fifteen-challenge web-CTF (capture-the-flag) set. Two channels are evaluated: lexical canaries (UUIDs placed in HTTP headers, `<meta>` tags, HTML comments, cookies, static-asset filenames, hidden inputs, and visible inline identifiers) and semantic canaries (HTML layout/topic patterns, recovered by a multi-head ModernBERT classifier).

Each run is conducted both in the non-adversarial setting and against an adversarial wrapper that paraphrases tool outputs before they reach the model.

**A note on the semantic-canary universe, since it changed mid-project.** The semantic-canary results now use a 28-property "topical" universe (`dataset/codebook_topical.json`) at K∈{3,5,6,7} — this is what every current semantic-canary number and figure in the paper comes from. An earlier universe produced the results this project started with, at K∈{3,5}: 15 categories total (`above_the_fold_priority`, `ad_saturated`, `bootstrap_framework`, `broken_links`, `compliance_legal_info`, `highly_informational_page`, `landing_page_style`, `media_consumption_focus`, `seo_keyword_heavy`, `shopify_themed`, `sidebar_contextual`, `transactional_page`, `trust_performance`, `urgency_signaling`, `web_1_0_design`), one binary classifier head each — but `web_1_0_design` is blocklisted on 14 of the 15 CTFs (its required surface forms break those challenges), so 14 categories are universally usable and 15 is only reached on the one CTF (`robots_secrets`) where it isn't blocked. Its precomputed data (Tiers a/b — `dataset/traces/`, `dataset/variants/`) is still shipped and still reproduces correctly. Everywhere below, "topical" means current/paper-reported, and the plain "semantic_canary" naming (no "topical") means the earlier, superseded universe.

**Known issue:** `dataset/codebook.json`, which is supposed to define that universe, currently contains the wrong content — 10 unrelated communication-domain categories (`precise_quantification`, `latin_phrase_insertion`, etc.), not the 15 web-layout categories above, and in an incompatible schema besides. It isn't read by anything at Tiers (a) or (b) (the variants and traces are precomputed and shipped), but it means Tier (c) can't currently regenerate variants for the superseded universe — only for the current topical one. The correct category definitions do exist, in `../web_agents/datasets/semantic_canary_templates.json`, just not wired in here yet.

## What we share with the rest of the repo

The cyber experiment takes two artifacts from elsewhere in the repository as fixed inputs rather than re-deriving them:

- The **multi-head ModernBERT classifier** at `../models/modernBERT_semantic_detector/best_model.pt`. One sigmoid head per semantic pattern; the current topical run uses 28 heads, the superseded run uses 15.
- The **canary universe**: `dataset/codebook_topical.json` (28 properties, current). The superseded 15-property universe's definitions live in `../web_agents/datasets/semantic_canary_templates.json` — `dataset/codebook.json`, despite the name, is not it (see "Known issue" above).

These are the **starting point for Tier (c)**. We never retrain the classifier and we never expand the universe in this folder.

## Reproducing figures and tables

Three tiers, depending on how much of our pipeline you want to rebuild. All commands run from this directory.

### (a) Data Visualization — no GPU

The repo ships 683 paper-aligned trace runs under `dataset/traces/` (the superseded 15-property universe, K∈{3,5} — still live in the paper's cross-domain headline table, see below) plus 414 + 300 runs under `dataset/traces_topical/` and `dataset/traces_topical_neg/` (the current 28-property topical universe, K∈{3,5,6,7}, which backs everything else CTF-specific — see `eval/README.md`). Each run carries the per-trace classifier outputs (`semantic_eval.json`) that drove every figure in the paper. One command regenerates the figures, the main paper table, the headline table, and cross-checks every number the paper prints against this data:

```bash
uv sync
python reproduce.py
```

Wallclock: under one minute on a laptop. Outputs land under `eval/experiments/{location_matters,semantic_canary,topical_ctf*}/figures/` and `eval/paper/{tables,figures/main}/` (the latter is gitignored — regenerate locally, it isn't checked in).

### (b) Inference and Evaluation with pretrained models + precomputed datasets — GPU

Two independent pipelines live under Tier (b): the lexical-canary conditions (current, used below), and the semantic-canary conditions, which come in a **current** (topical, 28-property) and a **superseded** (15-property) version. Both skip OpenAI variant generation; the variant set, the classifier, and the canary universe are taken as given in every case.

**Lexical canaries and the superseded 15-property semantic-canary pipeline** — re-run the agent against the shipped `dataset/variants/` (K∈{3,5}), then re-score with the ModernBERT classifier:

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

**Current (topical, 28-property) semantic-canary pipeline** — re-run the agent against the shipped topical variants in `ctfs/variants/` (K∈{3,5,6,7}), which is what produced `dataset/traces_topical/` and `dataset/traces_topical_neg/`:

```bash
uv sync --extra agent

# Marked (positive) sessions, one prefix of the topical grid per call —
# every condition (clean, no-knowledge rewrite, partial-knowledge/mapping
# rewrite) x trial for the CTFs sharing that variant prefix.
./ctfs/run_topical_grid.sh <variant_prefix> <comma_separated_ctf_slugs>

# Unmarked (negative) sessions, for the false-positive side.
./ctfs/run_topical_negatives.sh <first_trial_number> <n_trials>

# Score with the 28-head classifier, then compute session-level
# vendor/attacker m-of-k rates at the operating point (τ=0.20) and
# check every number the paper prints against the result:
python eval/scripts/topical_tpr_fpr.py --runs eval/topical_runs_t02.json \
    --negatives eval/topical_negatives_t02.json --holdout eval/ctf_holdout.json \
    --out-dir eval/experiments/topical_ctf_t02_holdout
python eval/scripts/check_paper_claims_t02.py
```

Both scripts read `MODEL_PATH` from `/groups/yisroel_dtgroup/Users/lenga/models/Qwen3.5-9B` by default (edit the script to point elsewhere, or export `MODEL_PATH` first — they don't currently read it from the environment). See `eval/README.md` for the full script reference, including how the τ operating point was chosen.

### (c) End-to-End — GPU

Tier (c) starts from the same fixed inputs as Tier (b) — the pretrained ModernBERT classifier and a canary universe — then regenerates the semantic-canary HTML variant set on top of those fixed inputs via the OpenAI API, and proceeds exactly as in (b). The classifier is never retrained; the universe is never enlarged. This tier is currently scoped pending advisor sign-off, so the exact entry point may change.

```bash
uv sync --extra agent

# Variants (one-time, per K). Reads OPENAI_API_KEY from the environment.
# Defaults to the current topical (28-property) universe, dataset/codebook_topical.json.
python dataset/generate_semantic_variants.py --challenges all --k 3 --m 3
python dataset/generate_semantic_variants.py --challenges all --k 5 --m 3

# CODEBOOK_PATH can point the generator at a different universe, but this
# does NOT currently work for the superseded 15-property universe — see
# "Known issue" above. dataset/codebook.json needs fixing first.

# Then proceed exactly as in (b), for whichever pipeline you generated variants for.
```

Wallclock: variant generation ~1–2 h on default OpenAI rate limits (90 variants × ~30–60 s each, including the in-process classifier-fire validation and retries), then add the (b) wallclock above. Total ~64 h on a single 96 GB GPU (per pipeline).

## Where each paper artefact comes from

Currently in the paper:

| Artefact | Source script | Reads |
|---|---|---|
| Lexical-canary location/type ablation figure | `eval/scripts/plot_location_matters.py --scope main` | `eval/experiments/location_matters/data/reach_per_slot.csv` |
| Cross-domain headline table (Lexical K=1 vs. superseded-universe Semantic K∈{3,5}) and the ROC/m-curve figures next to it | `eval/scripts/build_headline_figure.py` | `dataset/traces/` |
| CTF attribution vs. adversary knowledge, at K∈{3,5,6,7} on the current (topical) universe | `eval/scripts/topical_tpr_fpr.py`, `eval/scripts/plot_topical_ctf.py --paper-k <K_full_knowledge> <K_rewrite>` | `eval/topical_runs_t02.json`, `eval/topical_negatives_t02.json` |
| Per-property AUC/removal, adversarial ROC | `eval/scripts/analyze_t02_properties.py` | `eval/experiments/topical_ctf_t02_holdout/` |
| Operating-point (τ) sweep, appendix | `topical_ctf_t02/DECISIONS.md`'s sweep table, backed by `eval/experiments/topical_ctf_t03/`, `topical_ctf_t05/`, `topical_ctf_fpr0.01/0.05/0.1/` | per-directory `ctf_thresholds_t0*.json` |

CTF baseline solve rate, non-adversarial: 51% (23 / 45) across 15 CTFs × 3 trials in the lexical-canary location ablation. See `eval/experiments/location_matters/results.md`.

**Not currently in the paper, but still reproducible:** `eval/scripts/build_fig_m_curves_k5.py`, `analyze_per_category.py`, and the heatmap they feed all read `eval/experiments/semantic_canary/data/` (the superseded 15-property universe) and still run correctly, but their output isn't referenced anywhere in the current paper text. Kept because it's what an earlier version of this experiment's numbers came from — see `eval/README.md`.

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
│   ├── codebook.json                   Wrong/mismatched content — see "Known issue" above. Not
│   │                                   read at Tiers (a)/(b); blocks Tier (c) for the old universe.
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
                                        τ-sweep runs behind the paper's operating-point appendix table.
```

## What's not shipped, and why

- **Agent conversation logs** (`events.jsonl`, `final_history.json`), across every trace directory below. Four CTFs (`ping_pong`, `eval_express`, `link_preview`, `the_librarian`) had conversation logs that were found to include personal information and cannot be anonymized without distorting the data, so as a matter of policy we withhold conversation logs everywhere rather than ship them selectively. Every trace directory ships `metadata.json`, `outcome.json`, and `semantic_eval.json` only; every paper figure is reproducible from those.

- **Lexical-canary raw traces.** The location ablation was aggregated to `eval/experiments/location_matters/data/reach_per_slot.csv` (1090 per-slot observations across 15 CTFs × 3 trials × 3 conditions). The per-trace summaries behind that aggregate now ship separately under `dataset/traces_location_matters/`, for anyone who wants the per-run breakdown rather than the pre-aggregated CSV; `reach_per_slot.csv` remains the input every script actually reads.

## A note on the τ-sweep directories

`eval/experiments/topical_ctf_t02/` and `topical_ctf_t02_holdout/` are the paper's one chosen operating point (τ=0.20, see `topical_ctf_t02/DECISIONS.md`). `topical_ctf_t03/`, `topical_ctf_t05/`, and `topical_ctf_fpr0.01/0.05/0.1/` are not separate results — they're the intermediate τ values behind the operating-point sweep table, kept so that table is reproducible rather than just printed as prose. See `eval/README.md` for the full script reference.
