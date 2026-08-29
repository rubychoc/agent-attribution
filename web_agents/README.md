# web_agents

Experiments for **web-agent attribution via canary insertion**: embedding hidden
signals into HTML pages served to web agents, then recovering those signals to
identify which operator deployed the agent. Two canary families are studied.

| Directory | Family | Detection |
|---|---|---|
| [`lexical_canaries/`](lexical_canaries/) | unique tokens (UUIDs, fake citations, hidden HTML, zero-width Unicode) | exact string match, measured through real extraction pipelines |
| [`semantic_canaries/`](semantic_canaries/) | 28 topical patterns (`news_editorial`, `gambling_casino`, …) planted in the page | ModernBERT with gated-attention MIL pooling, 28 heads |
| [`speed_test/`](speed_test/) | — | how fast a vendor can search a corpus for a lexical canary |

`semantic_canaries/` also contains [`pipeline/`](semantic_canaries/pipeline/):
how the detector and the labelled test sets were built, as distinct from how
they are scored.

> **An earlier 15-label experiment was removed.** It used design-pattern
> semantics (`ad_saturated`, `shopify_themed`, …) over an 8k-document negative
> pool and produced the originally submitted semantic-canary numbers.
> `semantic_canaries/` replaced it; `git show 07408f4` recovers it. Two of its
> results are the reason for the replacement: it reported the attacker's FPR
> rule for both parties, and it binned documents by how many canaries were
> *planted* rather than how many survived relabeling.

---

## (a) Reproduce figures — no GPU

Everything here runs from committed results.

```bash
cd web_agents/eval/scripts

bash run_all.sh figures      # → eval/figures/regenerated/
```

That redraws both semantic-canary panels from
`semantic_canaries/results/submitted/` and prints the table behind them. The
drawn content is identical to the committed panels — only the PDF timestamp and
the matplotlib version string differ.

The same script also draws the current per-condition results, which sit at a
different operating point:

```bash
bash run_all.sh figures --source verified   # → eval/figures/regenerated/
```

`submitted/` is per-class FPR 0.10 (full-knowledge) and 0.30 (rephrase) over a
25-label library; `verified/` is FPR 0.01 over all 28, written by
`compute_tpr_fpr.py`. Same quantities, different thresholds, so the curves
differ — see
[`semantic_canaries/results/submitted/README.md`](semantic_canaries/results/submitted/README.md).

The lexical and speed figures come from the notebooks in `eval/`:

| Notebook | Produces |
|---|---|
| `eval/preprocessing_experiment_results.ipynb` | `eval/figures/lexical_survival.pdf`, `top_canary_types_mean_all_profiles.pdf` |
| `eval/plot_speedtest.ipynb` | `eval/figures/search_speed_plot.pdf` |

Every figure in this section regenerates from committed data. Nothing here
depends on the ~12 GB of datasets or on a GPU.

---

## (b) Re-score with the trained detector — GPU

Raw scores are stored rather than thresholded output, so changing the FPR
target is a re-run of the analysis alone, with no inference.

```bash
cd web_agents/eval/scripts

bash run_all.sh scoring score-neg   # corpus shards → per-shard scores
bash run_all.sh scoring score-pos   # 5 k-files × {clean, none, partial}
bash run_all.sh scoring analyze     # rates + figures (CPU only)
```

The detector and the evaluation data both ship via Git LFS and are found
automatically — `models/modernBERT_semantic_detector/` and
`datasets/semantic_canaries/` (20 corpus shards plus the five k-files, 2.5 GB
gzipped). `git lfs pull` fetches them; set `TOPICAL_MODEL_DIR` /
`TOPICAL_DATA_DIR` only to point elsewhere. See
[`semantic_canaries/README.md`](semantic_canaries/README.md) for the detector,
the three adversaries, and the defender/attacker split.

---

## (c) Rebuild the inputs end to end — GPU + OpenAI key

```bash
cd web_agents/eval/scripts

bash run_all.sh pipeline corpus        # ~200k pages from Common Crawl
bash run_all.sh pipeline generate      # plant k canaries          (OpenAI)
bash run_all.sh pipeline label         # 28 labels per document    (OpenAI)
bash run_all.sh pipeline verify-train  # second-opinion re-check   (GPU)
bash run_all.sh pipeline verify-test   # seed-only re-check        (GPU)
bash run_all.sh pipeline build         # assemble + pre-chunk
bash run_all.sh pipeline train         # fine-tune the detector    (GPU)
bash run_all.sh pipeline sweep         # threshold calibration     (GPU)
```

The verification stages are the long poles and the ones that matter most: they
decide the ground truth everything downstream is measured against. See
[`semantic_canaries/pipeline/README.md`](semantic_canaries/pipeline/README.md).

---

## Lexical canaries

```bash
cd web_agents/lexical_canaries
python beautifulsoup_rule_based_preprocessing.py   # → canary_results_beautiful_soup.json
python crawl4ai_rule_based_preprocessing.py        # → crawler_canary_crawl4ai.json
python crawl4ai_lm_extraction.py                   # → canary_lm_results.json  (OpenAI)
```

Each measures what fraction of each canary type survives a real agent-side HTML
preprocessing pipeline. Results are committed, so the notebook above plots
without re-running these.

---

## Requirements

```bash
pip install torch transformers scikit-learn numpy pandas tqdm matplotlib seaborn beautifulsoup4
```

| Variable | Needed by |
|---|---|
| `OPENAI_API_KEY` | `pipeline generate`, `pipeline label`, `scoring rephrase`, `crawl4ai_lm_extraction.py` |
| `TOPICAL_MODEL_DIR` | anything that loads the detector |
| `TOPICAL_DATA_DIR`, `TOPICAL_CORPUS_DIR` | pipeline stages, if the data lives outside the repo |
| `VERIFIER_MODEL` | the two verify stages |

Git LFS carries the detector (`models/modernBERT_semantic_detector/`, ~590 MB)
and the evaluation data (`datasets/semantic_canaries/`, 2.5 GB gzipped);
`git lfs pull` fetches both. The training corpus is not committed — see
`semantic_canaries/pipeline/README.md` for what each stage expects.

---

## Layout

```
web_agents/
├── datasets/
│   ├── raw_html.json                     base HTML corpus (lexical)
│   ├── html_with_lexical_canaries.json   HTML + embedded canary strings
│   ├── lexical_canary_templates.json     canary string templates
│   └── semantic_canaries/                git-lfs, gzipped, read as-is
│       ├── corpus/       20 shards, 199,807 pages   the negative pool
│       └── k_semantics/  5 files, planted positives + verified GT
│
├── lexical_canaries/                     survival through extraction pipelines
│   ├── beautifulsoup_rule_based_preprocessing.py
│   ├── crawl4ai_rule_based_preprocessing.py
│   ├── crawl4ai_lm_extraction.py
│   └── *.json                            committed survival results
│
├── semantic_canaries/                    28-label topical experiment
│   ├── labels.py model.py score_docs.py  detector + scoring
│   ├── compute_tpr_fpr.py plot_curves.py defender/attacker rates, figures
│   ├── results/  figures/  test_*.py
│   ├── run_all.sh                        scoring driver
│   └── pipeline/                         how the inputs were built (own README)
│
├── speed_test/
│   ├── search_test.py                    str.find vs token match
│   ├── run_experiments.py                sweep over corpus sizes
│   └── results/
│
└── eval/
    ├── figures/                          submitted panels + regenerated/
    ├── scripts/
    │   ├── run_all.sh                    section entry point
    │   ├── make_paper_figures.py         redraw panels from results
    │   ├── paper_style.py                shared figure style
    │   └── speedtest.sh
    ├── preprocessing_experiment_results.ipynb
    └── plot_speedtest.ipynb
```
