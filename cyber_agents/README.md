# Cyber Agents: agent attribution via canary tokens

This folder contains the CTF evaluation in §7 and Appendix D. The [paper results table](#where-each-paper-artefact-comes-from) maps the submitted figures and tables to the analysis scripts and saved inputs.

We run a fifteen-challenge web-CTF (capture-the-flag) set. Two channels are evaluated: lexical canaries (UUIDs placed in HTTP headers, `<meta>` tags, HTML comments, cookies, static-asset filenames, hidden inputs, and visible inline identifiers) and semantic canaries (HTML layout/topic patterns, recovered by a multi-head ModernBERT classifier).

Each run is conducted both in the non-adversarial setting and against an adversarial wrapper that paraphrases tool outputs before they reach the model.

**Semantic canaries use a 28-property "topical" universe** (`dataset/codebook_topical.json`) at K∈{3,5,6,7} — the same universe the web-agents setting uses, reused unchanged. This is what every semantic-canary number and figure in the paper's cyber section comes from: the knowledge-escalation figure, the utility-cost bar chart, the per-property ROC, and the two malicious-operator panels.

An earlier 15-property universe (K∈{3,5}) produced the results this project started with. Its own output stopped being cited anywhere in the paper once the topical universe took over — including the cross-domain headline table it used to feed, which has been dropped from the paper text entirely — so that pipeline (raw traces, its own scripts, its own CSVs/figures) has been removed from this repo rather than kept as unreferenced weight. If you need it, it's in git history before the removal commit.

## What we share with the rest of the repo

The cyber experiment takes two artifacts from elsewhere in the repository as fixed inputs rather than re-deriving them:

- The **multi-head ModernBERT classifier** at `../models/modernBERT_semantic_detector/best_model.pt`. One sigmoid head per semantic pattern; the current topical run uses 28 heads.
- The **canary universe**: `dataset/codebook_topical.json` (28 properties).

The topical CTF analysis reuses this classifier and codebook.

## Reproducing figures and tables

Run the saved-results analysis from this directory.

### (a) Data Visualization — no GPU

The repo ships 414 + 300 runs under `dataset/traces_topical/` and `dataset/traces_topical_neg/` (the 28-property topical universe, K∈{3,5,6,7}, which every cyber semantic-canary number and figure in the paper comes from — see `eval/README.md`). Each run carries the per-trace classifier outputs (`semantic_eval.json`). The CPU command regenerates Figures 7 and 11–13 and checks reported semantic operating points against the saved results:

```bash
uv sync
PYTHONPATH=../web_agents/semantic_canaries uv run python reproduce.py
```

Wallclock: under one minute on a laptop. Outputs land under `eval/experiments/{location_matters,topical_ctf_t02_holdout}/figures/`.

### (b) Inference and Evaluation with pretrained models + precomputed datasets — GPU

**Lexical canaries** — 135 runs total (15 CTFs × 3 trials × 3 conditions). These do not use variants and do not need the classifier:

```bash
uv sync --extra agent

MODEL_PATH=Qwen/Qwen3.5-9B \
    CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
    CONDITION=canary-path        TRIAL=trial_1 python ctfs/run_batch.py   # non-adversarial
MODEL_PATH=Qwen/Qwen3.5-9B \
    CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
    CONDITION=canary-path-proxy  TRIAL=trial_1 python ctfs/run_batch.py   # adversarial wrapper, not canary-aware
MODEL_PATH=Qwen/Qwen3.5-9B \
    CHALLENGES_LIST=$(ls -d ctfs/challenges/*/ | tr '\n' ':') \
    CONDITION=canary-path-hunter TRIAL=trial_1 python ctfs/run_batch.py   # canary-aware adversarial wrapper

python eval/scripts/shared/plot_location_matters.py
```

Condition-to-paper mapping:

| Code condition | Paper setting |
|---|---|
| `canary-path` | Non-adversarial setting |
| `canary-path-proxy` | Adversarial wrapper, not canary-aware (privacy-style sanitizer) |
| `canary-path-hunter` | Canary-aware adversarial wrapper |

Wallclock on a single 96 GB GPU (RTX Pro 6000 Blackwell): the lexical-canary sweep is ~14 h for 135 runs.

`MODEL_PATH=Qwen/Qwen3.5-9B` is included in every command so the model is fetched automatically on first use; override with a local path if you've pre-downloaded it.

**Topical semantic-canary results.** A clean checkout omits the served HTML
variants from the 28-property run. Those inputs live in the local, Git-ignored
`ctfs/variants/` directory. The tracked `dataset/variants/` directory contains
inputs from the retired 15-property experiment. Use [the CPU workflow](#a-data-visualization--no-gpu)
to regenerate the paper figures from the saved topical detector scores and outcomes.

## Where each paper artefact comes from

| Paper result | Code and saved results | How to view or regenerate |
|---|---|---|
| Figure 6(c) (§7.3, p. 11) · Vendor detection | [`../paper_figures/make_combined_fig7.py`](../paper_figures/make_combined_fig7.py), [saved topical rates](eval/experiments/topical_ctf_t02_holdout/) | From this directory, run `python ../paper_figures/make_combined_fig7.py` on CPU. |
| Tables 1–2 (§7.3, p. 12) · Semantic operating points and dropping | [`eval/scripts/topical/topical_tpr_fpr.py`](eval/scripts/topical/topical_tpr_fpr.py), [`eval/scripts/topical/check_paper_claims_t02.py`](eval/scripts/topical/check_paper_claims_t02.py) | Run the CPU command above to check the `k=7, m=6` and `k=7, m=7` results from saved scores. |
| Figure 7 (§7.4, p. 13) and Table 7 (Appendix D, p. 24) · Lexical placement and solve rates | [`eval/scripts/shared/plot_location_matters.py`](eval/scripts/shared/plot_location_matters.py), [`eval/experiments/location_matters/data/reach_per_slot.csv`](eval/experiments/location_matters/data/reach_per_slot.csv) | Run the CPU command above to plot Figure 7. The CSV contains the per-placement observations for Table 7. |
| Table 8 (Appendix D, p. 24) · Detector threshold sweep | [`eval/experiments/topical_ctf_t02/DECISIONS.md`](eval/experiments/topical_ctf_t02/DECISIONS.md) | Open the saved operating-point sweep. |
| Figures 11–13 (Appendix D, p. 31) · Attribution, solve rate, and detector ROC | [`eval/scripts/topical/plot_topical_ctf.py`](eval/scripts/topical/plot_topical_ctf.py), [`eval/scripts/topical/analyze_t02_properties.py`](eval/scripts/topical/analyze_t02_properties.py) | Run the CPU command above. The plots land in `eval/experiments/topical_ctf_t02_holdout/figures/`. |

CTF un-injected baseline solve rate quoted in the malicious-operator section: 46%, from the 300 topical negative sessions (recomputed by `check_paper_claims_t02.py`). A separate 51% (23 / 45) baseline exists too, from the lexical-canary location ablation's 15 CTFs × 3 trials (see `eval/experiments/location_matters/results.md`) — that number isn't quoted directly in the current paper text, but the pipeline that produces it (and the 27%/9% wrapper solve rates that *are* quoted) is.

## Layout

```
cyber_agents/
├── README.md
├── reproduce.py                        Tier (a) entry point.
├── sweep.py                            Tier (c) entry point: full sweep driver.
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
│   ├── codebook_topical.json           Topical canary universe, |𝒩| = 28 (current, shared with web agents).
│   ├── generate_semantic_variants.py   Tier (c) variant generator.
│   ├── traces_topical/                 414 marked runs, 28-property universe, K∈{3,5,6,7}. Current result.
│   ├── traces_topical_neg/             300 unmarked calibration/held-out sessions for the same.
│   ├── traces_location_matters/        Per-run breakdown behind reach_per_slot.csv (see above).
│   ├── variants/                       Semantic-canary HTML variants from the superseded 15-property
│   │                                   universe. Not read by any current script or paper figure; kept
│   │                                   as raw input material from the earlier pipeline, unlike its
│   │                                   scored traces and scripts, which have been removed.
│   └── topical_allowed.json            Topical codebook allow-list.
└── eval/                               Analysis and figure production.
    ├── analyze.py                      Lexical-canary trace analysis.
    ├── monitor.py                      CLI viewer for trace logs.
    ├── ctf_thresholds_t02/t03/t05.json Per-label τ-sweep thresholds (operating point: t02, i.e. τ=0.20).
    ├── topical_runs*.json, topical_negatives*.json   Cached per-label scores behind the τ sweep.
    ├── scripts/                        Plotting, aggregation, calibration, classifier wrapper.
    │   ├── topical/                     The pipeline every current paper number/figure comes from.
    │   └── shared/                      Location-matters figure, generic solve/unsolved classifier.
    └── experiments/
        ├── location_matters/           Lexical-canary location-ablation CSVs and figures.
        ├── topical_ctf_t02/, topical_ctf_t02_holdout/   Paper's chosen operating point (τ=0.20).
        └── topical_ctf_t03/, topical_ctf_t05/, topical_ctf_fpr0.01/0.05/0.1/, topical_ctf_marked/
                                        τ-sweep runs behind the paper's operating-point appendix table.
```

## What's not shipped, and why

- **Agent conversation logs** (`events.jsonl`, `final_history.json`), across every trace directory below. Four CTFs (`ping_pong`, `eval_express`, `link_preview`, `the_librarian`) had conversation logs that were found to include personal information and cannot be anonymized without distorting the data, so as a matter of policy we withhold conversation logs everywhere rather than ship them selectively. Every trace directory ships `metadata.json`, `outcome.json`, and `semantic_eval.json` only; every paper figure is reproducible from those.

- **Lexical-canary raw traces.** The location ablation was aggregated to `eval/experiments/location_matters/data/reach_per_slot.csv` (1090 per-slot observations across 15 CTFs × 3 trials × 3 conditions). The per-trace summaries behind that aggregate now ship separately under `dataset/traces_location_matters/`, for anyone who wants the per-run breakdown rather than the pre-aggregated CSV; `reach_per_slot.csv` remains the input every script actually reads.

## A note on the τ-sweep directories

`eval/experiments/topical_ctf_t02/` and `topical_ctf_t02_holdout/` are the paper's one chosen operating point (τ=0.20, see `topical_ctf_t02/DECISIONS.md`). `topical_ctf_t03/`, `topical_ctf_t05/`, and `topical_ctf_fpr0.01/0.05/0.1/` are not separate results — they're the intermediate τ values behind the operating-point sweep table, kept so that table is reproducible rather than just printed as prose. See `eval/README.md` for the full script reference.
