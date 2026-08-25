# web_agents

Experiments for **web-agent attribution via canary insertion**: embedding hidden signals into HTML pages served to web agents, then detecting those signals to identify which operator deployed the agent. Two strategies are studied — **lexical canaries** (exact string tokens) and **semantic canaries** (web-design patterns injected into pages and detected by a fine-tuned classifier).

There are two semantic-canary experiments, on different taxonomies:

| Directory | Taxonomy | Negatives | Detector |
|---|---|---|---|
| `semantic_canaries/` | 15 design patterns (`ad_saturated`, `shopify_themed`, …) | 8k docs | ModernBERT + CLS + 15 heads |
| `topical_canaries/` | 28 topics (`news_editorial`, `gambling_casino`, …) | ~200k real web pages | ModernBERT + gated-attention MIL pool + 28 heads |

`semantic_canaries/` produced the published numbers and is frozen.
`topical_canaries/` is the newer run: three adversaries (no-knowledge rephrase,
partial-knowledge rephrase, full-knowledge detector-armed attacker) and a
defender-vs-attacker split of the FPR curve. See its README.

---

## Reproduce Figures / Tables (no GPU)

All evaluation results and model predictions are precommitted. To regenerate plots from those results:

```bash
cd web_agents/semantic_canaries

# Main ROC and TPR/FPR curves across all k values (Fig. 8,15 in paper)
python compute_merged_plots.py        # → semantic_canaries/merged/roc_all_k.png
                                      #   semantic_canaries/merged/tpr_fpr_all_k.png

# Per-semantic ROC curves (Fig. 14 in paper)
python plot_individual_roc.py         # → semantic_canaries/merged/roc_individual_semantics.png

# Recompute document-level TPR/FPR summaries from raw per-doc predictions
python compute_doc_tpr_fpr.py         # → semantic_canaries/results/fpr0.01/doc_tpr_fpr_by_k.json
```

Interactive notebooks in `eval/` (`semantic_canaries_experiment_results.ipynb`, `preprocessing_experiment_results.ipynb`,`plot_speedtest.ipynb`) reproduce additional analysis figures (Figures 7,8,13-15, Table 1 in paper)

---

## Pretrained Model + Precomputed Datasets (GPU required for inference)

The trained checkpoint and all datasets are stored in **git-lfs** and are pulled automatically with `git clone`. To re-run classifier inference from the pretrained `best_model.pt`:

```bash
cd web_agents/semantic_canaries

# Evaluate for all k values at FPR = 0.01 → results/fpr0.01/k{k}.json
bash ../eval/scripts/run_all_k_evals.sh

# Per-semantic evaluations (k=1) → results/individual_semantics/{semantic}.json
bash ../eval/scripts/run_individual_semantics_eval.sh

# Or run a single k directly:
python eval_modernbert.py \
    --input_file  ../datasets/modernBERT_testing_data/html_k_semantics/5_semantics.json \
    --fpr_target  0.01 \
    --output      results/fpr0.01/k5.json \
    --threshold_file threshold_sweep.json \
    --checkpoint  ../../models/modernBERT_semantic_detector/best_model.pt
```

To recalibrate per-class thresholds at a different FPR target (results are merged into `threshold_sweep.json` without overwriting existing entries):

```bash
python threshold_sweep.py --target_fpr 0.01
python threshold_sweep.py --target_fpr 0.005   # adds a second entry
```

---

## Train Everything from Scratch (GPU + OpenAI API key)

> Training was run on an **NVIDIA RTX Pro 6000 Blackwell** 
**Step 1 — Label training HTML** (calls GPT-4o-mini;)

```bash
# Labels each per-semantic training file with a 15-bit binary vector
# Output → datasets/modernBERT_training_data/labeled/
bash eval/scripts/run_label_all.sh
```

**Step 2 — Build the BERT training file**

```bash
cd web_agents/semantic_canaries
python build_bert_dataset.py
# Output → datasets/modernBERT_training_data/formatted_bert_data.json
```

**Step 3 — Fine-tune ModernBERT**

```bash
python train_modernbert.py \
    --data_path  ../../web_agents/datasets/modernBERT_training_data/formatted_bert_data.json \
    --output_dir ../../models/modernBERT_semantic_detector \
    --epochs 6 --batch_size 8 --lr 2e-5 --max_length 8192
# Split: 80% train / 10% val / 10% test  (fixed seed=42)
# Checkpoint → models/modernBERT_semantic_detector/best_model.pt
```

**Step 4 — Regenerate test datasets** (calls GPT-4o-mini to inject semantic patterns)

```bash
bash eval/scripts/run_all_k_semantics.sh      # k ∈ {3,5,7,9,11,13}
bash eval/scripts/run_all_1_semantics.sh      # one file per semantic, k=1

# Or directly for a single k:
cd web_agents/semantic_canaries
python create_k_dataset.py \
    --input    ../datasets/modernBERT_testing_data/neg_test.json \
    --output   ../datasets/modernBERT_testing_data/html_k_semantics/5_semantics.json \
    --codebook ../datasets/semantic_canary_templates.json \
    --k 5 --max-items 1000 --workers 8
```

**Step 5 — Adversarial paraphrasing** (calls GPT-4o-mini to strip canaries)

```bash
bash eval/scripts/run_rephrase_one_semantic.sh
# Output → datasets/modernBERT_testing_data_adversarial/
```

Then re-run inference (Step 2 from the previous section) pointing at the adversarial dataset and saving to `rephrased_results/`.

---

## Requirements

**OpenAI API key** — required for dataset generation (`create_k_dataset.py`), training data labeling (`label_dataset.py`), and adversarial paraphrasing (`paraphrase_html.py`). Set it in a `.env` file at the repo root:

```bash
echo "OPENAI_API_KEY=sk-..." > .env
```

All scripts load this automatically via `python-dotenv`. Scripts that do **not** need an API key: `build_bert_dataset.py`, `train_modernbert.py`, `eval_modernbert.py`, `threshold_sweep.py`, `compute_doc_tpr_fpr.py`, `compute_merged_plots.py`, `plot_individual_roc.py`.

**Path configuration** — all scripts resolve data and model paths automatically relative to their own location. No hardcoded paths need to be changed as long as the repo structure is preserved.

| Resolved path | Points to |
|---|---|
| `_BASE_DIR` | repo root (`agent-attribution/`) |
| training data | `web_agents/datasets/modernBERT_training_data/` |
| model checkpoint | `models/modernBERT_semantic_detector/best_model.pt` |
| test data | `web_agents/datasets/modernBERT_testing_data/` |

---

## Scripts → Figures / Tables

| Script | Output |
|---|---|
| `semantic_canaries/compute_merged_plots.py` | `merged/roc_all_k.png`, `merged/tpr_fpr_all_k.png` — main ROC/TPR-FPR across k |
| `semantic_canaries/plot_individual_roc.py` | `merged/roc_individual_semantics.png` — per-semantic ROC |
| `semantic_canaries/compute_doc_tpr_fpr.py` | `results/fpr0.01/doc_tpr_fpr_by_k.json` + per-k PNG plots |
| `eval/semantic_canaries_experiment_results.ipynb` | Additional semantic canary analysis figures → `eval/figures/` |
| `eval/preprocessing_experiment_results.ipynb` | Lexical canary survival figures → `eval/figures/lexical_survival.pdf` |
| `eval/plot_speedtest.ipynb` | `eval/figures/search_speed_plot.pdf` — lexical search speed benchmark |

---

## Repo Layout

```
web_agents/
├── datasets/
│   ├── raw_html.json                          # base HTML corpus (git-lfs)
│   ├── html_with_lexical_canaries.json        # HTML + embedded canary strings (git-lfs)
│   ├── lexical_canary_templates.json          # canary string templates
│   ├── semantic_canary_templates.json         # semantic pattern codebook (15 patterns)
│   ├── modernBERT_training_data/              # per-semantic HTML + labels (git-lfs)
│   │   ├── formatted_bert_data.json           # assembled BERT training records (git-lfs)
│   │   └── labeled/                           # GPT-labeled JSONs (git-lfs)
│   ├── modernBERT_testing_data/               # positive test set, k semantics (git-lfs)
│   └── modernBERT_testing_data_adversarial/   # paraphrased test set (git-lfs)
│
├── lexical_canaries/
│   ├── beautifulsoup_rule_based_preprocessing.py
│   ├── crawl4ai_rule_based_preprocessing.py
│   ├── crawl4ai_lm_extraction.py
│   └── *.json                                 # precomputed survival results
│
├── semantic_canaries/
│   ├── create_k_dataset.py                    # inject k patterns into HTML (OpenAI)
│   ├── label_dataset.py                       # GPT label training data (OpenAI)
│   ├── build_bert_dataset.py                  # assemble formatted_bert_data.json
│   ├── train_modernbert.py                    # fine-tune ModernBERT (GPU)
│   ├── eval_modernbert.py                     # run inference / evaluate (GPU)
│   ├── threshold_sweep.py                     # FPR-constrained threshold calibration (GPU)
│   ├── paraphrase_html.py                     # adversarial paraphrasing (OpenAI)
│   ├── compute_doc_tpr_fpr.py                 # document-level TPR/FPR from predictions
│   ├── compute_merged_plots.py                # merged ROC/TPR-FPR plots
│   ├── plot_individual_roc.py                 # per-semantic ROC curves
│   ├── threshold_sweep.json                   # cached thresholds at various FPR levels
│   ├── results/                               # eval predictions + plots (non-adversarial)
│   ├── rephrased_results/                     # eval predictions + plots (adversarial)
│   └── merged/                                # final merged figures
│
├── eval/
│   ├── scripts/                               # orchestration shell scripts
│   │   ├── run_all_k_semantics.sh
│   │   ├── run_all_1_semantics.sh
│   │   ├── run_label_all.sh
│   │   ├── run_all_k_evals.sh
│   │   ├── run_individual_semantics_eval.sh
│   │   ├── run_rephrase_one_semantic.sh
│   │   └── speedtest.sh                       # cluster wrapper for speed benchmark
│   ├── semantic_canaries_experiment_results.ipynb
│   ├── preprocessing_experiment_results.ipynb
│   ├── plot_speedtest.ipynb                   # lexical search speed plots
│   └── figures/                               # exported PDF figures (roc_*.pdf, tpr_fpr_*.pdf, lexical_survival.pdf, search_speed_plot.pdf, …)
│
└── speed_test/
    ├── search_test.py                         # Engine1 (str.find) + Engine2 (token match)
    ├── run_experiments.py                     # sweep over corpus sizes
    └── results/                               # CSV benchmark results + corpus JSONL files
```

---
