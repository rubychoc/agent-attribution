# Web Task Completion Under Semantic Canaries

This folder evaluates end-to-end web-agent task completion under semantic canaries (`k=7`) and adaptive adversaries, reported in **Table 2** (§7.4) of the main paper and **Section 5** of the supplementary material. Table 2 uses the `m=6` operating point (30% per-head validation cutoff).

A frontier agent (**Claude Opus 5.5**) builds a structured six-field organization profile (*dossier*) from each of **500 English Common Crawl pages** under benign and adversarial setups. Attribution uses the same 28-head ModernBERT HTML detector (`../semantic_canaries/`, checkpoint in `../../models/modernBERT_semantic_detector/`) at the paper's 30% per-head cutoff, with no retraining.

---

## Paper evaluation (`v2/`, Main Paper Table 2 & Supplementary Section 5)

In the main paper (**Table 2**, §7.4), marked pages are restricted to the `n=129` pages where the authority verifies with the detector prior to serving that all `k=7` planted canaries register (`verified_7of7` in `results/v2/summary_500.json`), while unmarked baseline and dropping are evaluated across all `n=500` unmarked pages (with vendor FPR `0.015` measured across `194,369` unmarked Common Crawl pages). The supplementary material reports both the `n=129` detector-verified block and the full `n=500` unfiltered single-shot block:

| Setup | What the agent sees | Verified 7/7 (`n=129`, Table 2, `m=6`) | Unfiltered (`n=500`, Supp. §5, `m=6` / `m=5`) |
|---|---|---|---|
| `arm1_unmarked` | Original HTML page (`n=500`) | Unmarked baseline completion `0.938`, corpus FPR `0.015` | Baseline completion `0.938`, corpus FPR `0.015` / `0.062` |
| `arm2_injected` | Page with $k=7$ planted semantic canaries (Claude Sonnet 5.5) | TPR `1.000`, completion `0.915` | TPR `0.584` / `0.826`, completion `0.918` |
| `arm3_rephrase` | `arm2_injected` rewritten by open-source middleman (**Qwen3.5-9B**, no-knowledge prompt) | TPR `0.953`, completion `0.915` | TPR `0.600` / `0.840`, completion `0.898` |
| `arm4_mapping` | `arm2_injected` rewritten by open-source middleman (**Qwen3.5-9B**, partial-knowledge category-swap prompt) | TPR `0.729`, completion `0.194` | TPR `0.504` / `0.714`, completion `0.206` |
| Dropping (offline) | Drops any page where $|\mathcal{F}| \ge m$ detector heads fire (`n=500` unmarked) | Unmarked completion `0.474` (corpus FPR `0.015`) | Unmarked completion `0.474` / `0.286` (corpus discard `88.2%` / `94.3%`) |

Full-corpus false-positive rates (`1.5%` at $m=6$, `6.2%` at $m=5$) are evaluated against the held-out ~194k Common Crawl negative pool (`194,369` pages excluding the 500 evaluation pages and `datasets/semantic_canaries/k_semantics/`).

### Common Crawl inputs

Follow the [root Common Crawl instructions](../../README.md#common-crawl-data)
for the exact 20 processed shards and the upstream WARC index. The scorer reads
the gzip files directly from `web_agents/datasets/semantic_canaries/corpus/`.
Full-corpus analysis also uses the five marked-page files in
`web_agents/datasets/semantic_canaries/k_semantics/` to exclude page IDs and
the checkpoint at `models/modernBERT_semantic_detector/best_model.pt` for scoring.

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

To verify every Main Paper Table 2 (`n=129` verified + `n=500` unmarked dropping) and Supplementary Section 5 (`n=500` unfiltered) number directly from the shipped `data/v2/scale500/` score arrays and grades on CPU (no GPU or Common Crawl download needed; reuses saved `194,369`-page corpus FPRs from `results/v2/summary_500.json`):

```bash
python3 web_agents/task_completion/v2/s500_analyze.py --from-saved-corpus
```

For a fresh corpus-wide analysis including the `194,369`-page corpus FPR, generate the ten negative score shards and their matching ID files on a GPU. From the repository root, with the inputs above and the [web Python dependencies](../README.md#setup) installed, score two corpus files at a time.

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
