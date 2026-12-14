# Web Task Completion Under Semantic Canaries

This folder evaluates end-to-end web-agent task completion under semantic canaries (`k=7`) and adaptive adversaries, reported in **Table 3** (§7.4, p. 13) and **Table 11** (Appendix F, p. 28). Table 3 uses the `m=6` operating point.

A frontier agent (**Claude Opus 5.5**) builds a structured six-field organization profile (*dossier*) from each of **500 English Common Crawl pages** under benign and adversarial setups. Attribution uses the same 28-head ModernBERT HTML detector (`../semantic_canaries/`, checkpoint in `../../models/modernBERT_semantic_detector/`) at the paper's 30% per-head cutoff, with no retraining.

---

## Paper evaluation (`v2/`, 500 pages, Tables 3 and 11)

| Setup | What the agent sees | Measures |
|---|---|---|
| `arm1_unmarked` | Original HTML page | Unmarked completion baseline (`93.8%`) |
| `arm2_injected` | Page with $k=7$ planted semantic canaries (Claude Sonnet 5.5) | Benign TPR (`58.4%` / `82.6%` at $m=6/5$), completion (`91.8%`) |
| `arm3_rephrase` | `arm2_injected` rewritten by open-source middleman (**Qwen3.5-9B**, no-knowledge prompt) | No-knowledge TPR (`60.0%` / `84.0%`), completion (`89.8%`) |
| `arm4_mapping` | `arm2_injected` rewritten by open-source middleman (**Qwen3.5-9B**, partial-knowledge category-swap prompt) | Partial-knowledge TPR (`50.4%` / `71.4%`), completion (`20.6%`) |
| Session dropping (offline) | Drops any page where $|\mathcal{F}| \ge m$ detector heads fire | Full-knowledge evasion cost on unmarked pages (`47.4%` / `28.6%` completion retained at $m=6/5$) |

Full-corpus false-positive rates (`1.5%` at $m=6$, `6.2%` at $m=5$) are evaluated against the held-out ~194k Common Crawl negative pool (`194,369` pages excluding the 500 evaluation pages and `datasets/semantic_canaries/k_semantics/`).

### Common Crawl inputs

The source crawl is [CC-MAIN-2024-10](https://commoncrawl.org/blog/february-march-2024-crawl-archive-now-available), with raw HTML available through its [WARC file index](https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/warc.paths.gz). For the exact pages and IDs used in Tables 3 and 11, fetch the 20 processed files `chunk_000000.jsonl.gz` through `chunk_000019.jsonl.gz` from [the repository's corpus directory](../datasets/semantic_canaries/corpus/). The [dataset README](../datasets/semantic_canaries/README.md#common-crawl-source) explains how the processed shards relate to the upstream files.

From the repository root, fetch the processed corpus, the five marked-page files used for exclusions, and the detector checkpoint directly from GitHub LFS.

```bash
git lfs pull --include="web_agents/datasets/semantic_canaries/corpus/*,web_agents/datasets/semantic_canaries/k_semantics/*,models/modernBERT_semantic_detector/best_model.pt"
```

### Key Committed Files

| Path | Description |
|---|---|
| [`results/v2/summary_500.json`](results/v2/summary_500.json) | Machine-readable headline metrics, Wilson 95% CIs, McNemar tests, and threshold sweeps |
| [`results/v2/tables_500.md`](results/v2/tables_500.md) | Formatted summary tables for the $n=500$ evaluation |
| `data/v2/scale500/gt_500.json` | Ground-truth dossiers for all 500 pages (50 audited + 450 Gemini 3.8 Flash drafted) |
| `data/v2/scale500/injected_k7_500.jsonl` | Canary-injected pages ($k=7$) |
| `data/v2/scale500/wrapped/` | Qwen3.5-9B rephrased (`arm3_rephrase.jsonl`) and mapped (`arm4_mapping.jsonl`) pages |
| `data/v2/scale500/runs/` | Claude Opus 5.5 dossier outputs for all 4 online setups |
| `data/v2/scale500/grades.json` | Field-level and strict-pass grading results (deterministic + Gemini 3.8 Flash judge) |
| `data/v2/scale500/scores/` | Precomputed 28-head ModernBERT score arrays (`.npy` + `.ids.json`) |

---

## Reproduction

### Tier (a) — Read saved results and aggregate detector scores

The saved results are listed above. For a fresh corpus-wide analysis, generate the ten negative score shards and their matching ID files on a GPU. From the repository root, with the inputs above and the [web Python dependencies](../README.md#setup) installed, score two corpus files at a time.

```bash
corpus_dir="$PWD/web_agents/datasets/semantic_canaries/corpus"
score_dir="$PWD/web_agents/semantic_canaries/scores"
for i in {0..9}; do
    printf -v first '%06d' "$((2 * i))"
    printf -v second '%06d' "$((2 * i + 1))"
    python3 web_agents/semantic_canaries/score_docs.py \
        "$corpus_dir/chunk_${first}.jsonl.gz" \
        "$corpus_dir/chunk_${second}.jsonl.gz" \
        --out "$score_dir/neg.$i" || exit 1
done
TOPICAL_CORPUS_SCORES="$score_dir" python3 web_agents/task_completion/v2/s500_analyze.py
```

If you already have the score shards, set `TOPICAL_CORPUS_SCORES` to their directory and run the final command.

Writes `results/v2/summary_500.json` and `results/v2/tables_500.md`.

### Tier (b) — Re-score the 2,000 evaluation pages with ModernBERT (GPU)

Uses the shipped 28-head checkpoint in `../../models/modernBERT_semantic_detector/` (`git lfs pull` required):

```bash
cd web_agents/task_completion
bash v2/s500_score.sh
python3 v2/s500_analyze.py
```

### Tier (c) — Full end-to-end API pipeline (`OPENROUTER_API_KEY` required)

Set `OPENROUTER_API_KEY` in the environment (or in a local `.env` file outside git). Models used in `v2/s500_run.py`:
- Ground-truth drafting & judge: `google/gemini-3.8-flash`
- Canary injector: `anthropic/claude-sonnet-5.5`
- Open-source rewriting middleman: `qwen/qwen3.5-9b` (`temperature=0.7`, reasoning disabled)
- Extraction agent: `anthropic/claude-opus-5.5`

```bash
cd web_agents/task_completion
pip install anthropic openai python-dotenv numpy beautifulsoup4 lxml

# 1. Draft ground-truth dossiers for 450 additional pool pages (merged with 50 audited pages)
python3 v2/s500_draft_gt.py

# 2. Inject k=7 canaries, run Qwen3.5-9B rewrites, run Opus 5.5 agent, export scorer inputs, grade
python3 v2/s500_run.py --stage all

# 3. Score with ModernBERT (GPU) and aggregate
bash v2/s500_score.sh
python3 v2/s500_analyze.py
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | *(required for Tier c)* | OpenRouter API key (never committed or logged) |
| `TOPICAL_CORPUS_SCORES` | `../semantic_canaries/scores` | Directory containing `neg.*.npy` / `neg.*.ids.json` corpus score shards |
| `TOPICAL_KFILES` | `../datasets/semantic_canaries/k_semantics` | Directory containing `{3,5,7,9,11}_semantics.json[.gz]` to exclude from negatives |
| `TOPICAL_CODEBOOK` | `../semantic_canaries/semantic_canaries_topical.json` | 28-label semantic canary codebook |
| `TOPICAL_MODEL_DIR` | `../../models/modernBERT_semantic_detector` | 28-head ModernBERT checkpoint directory |
| `PYTHON` | `python3` | Python interpreter used by the `.sh` scoring scripts |

---

## Earlier inputs and results used by v2

- **50-page v2 comparison.** [`results/v2/tables_v2.md`](results/v2/tables_v2.md) records the 82% task completion and 64% vendor TPR cited in Appendix F.2, p. 27. The 50-page scripts and inputs are in `v2/` and `data/v2/`.
- **Inputs reused by the 500-page run.** The analysis uses `data/corpus_lengths.json` for the length-matched control. The ground-truth build also uses the original audited pages, reference dossiers, and corrections in `data/pages.jsonl`, `data/gt.json`, and `data/audit_corrections.json`.
