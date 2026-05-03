# web_agents

This directory contains experiments for **web-agent attribution via canary fingerprinting**: embedding hidden signals into HTML pages that survive preprocessing and can later be detected to attribute which operator/agent a web agent is working for.

Two complementary fingerprinting strategies are studied — **lexical canaries** (exact string tokens hidden in HTML) and **semantic canaries** (structural web-design patterns injected into page content and detected by a fine-tuned classifier).

---

## Directory Overview

```
web_agents/
├── datasets/               # All data files
├── lexical_canaries/       # Lexical canary survival experiments
├── semantic_canaries/      # Semantic canary detection pipeline
├── eval/                   # Evaluation scripts and output figures
└── speed_test/             # Canary search engine benchmarks
```

---

## `datasets/`

Shared data used across experiments.

| File / Folder | Description |
|---|---|
| `raw_html.json` | Raw HTML pages (base corpus) |
| `html_with_lexical_canaries.json` | HTML pages with embedded lexical canary strings |
| `lexical_canary_templates.json` | Templates defining lexical canary formats |
| `semantic_canary_templates.json` | Templates for semantic canary injection |
| `modernBERT_training_data/` | Training data for the ModernBERT classifier (labeled HTML + formatted BERT records) |
| `modernBERT_testing_data/` | Test set: HTML pages with k semantic patterns injected (positive examples) |
| `modernBERT_testing_data_adversarial/` | Adversarial test set: same pages after LLM paraphrasing |

---

## `lexical_canaries/`

Experiments testing whether short canary strings survive common HTML preprocessing pipelines used by web-crawling agents.

| File | Description |
|---|---|
| `beautifulsoup_rule_based_preprocessing.py` | Tests canary survival through three BeautifulSoup profiles: lxml prettify (structure normalisation), html.parser `get_text` (text extraction), and html5lib minimal encoding. |
| `crawl4ai_rule_based_preprocessing.py` | Tests canary survival through Crawl4AI's rule-based async crawler. |
| `crawl4ai_lm_extraction.py` | Tests canary survival when Crawl4AI uses GPT-4o-mini to extract and summarize page content. |
| `canary_results_beautiful_soup.json` | Output results from the BeautifulSoup pipeline. |
| `crawler_canary_crawl4ai.json` | Output results from the Crawl4AI rule-based pipeline. |
| `canary_lm_results.json` | Output results from the LLM extraction pipeline. |

---

## `semantic_canaries/`

The main pipeline for semantic fingerprinting. The idea is to inject identifiable **web-design patterns** (semantics) into HTML and then detect them with a classifier — even after adversarial paraphrasing.

### The 15 Semantic Categories

`above_the_fold_priority`, `ad_saturated`, `bootstrap_framework`, `broken_links`, `compliance_legal_info`, `highly_informational_page`, `landing_page_style`, `media_consumption_focus`, `seo_keyword_heavy`, `shopify_themed`, `sidebar_contextual`, `transactional_page`, `trust_performance`, `urgency_signaling`, `web_1_0_design`

### Pipeline Scripts

| File | Description |
|---|---|
| `create_k_dataset.py` | Injects exactly k semantic patterns into HTML documents using GPT-4o-mini. Produces datasets for k = 1, 3, 5, … 13. |
| `label_dataset.py` | Labels HTML documents with a binary multi-label vector (one bit per semantic) using GPT-4o-mini. Used to create ground-truth training labels. |
| `build_bert_dataset.py` | Assembles `formatted_bert_data.json` from labeled JSON files and their source HTML, for training ModernBERT. |
| `train_modernbert.py` | Fine-tunes `answerdotai/ModernBERT-base` with 15 independent binary classification heads and masked BCE loss. Saves `best_model.pt`. |
| `eval_modernbert.py` | Evaluates the trained classifier. Two modes: `test_set` (reproduces train/val/test split) and `file` (inference on an external JSON file). |
| `threshold_sweep.py` | Computes per-class FPR-constrained classification thresholds (e.g. FPR ≤ 1%). Results cached in `threshold_sweep.json`. |
| `paraphrase_html.py` | **Adversarial baseline**: sends HTML to GPT-4o-mini instructed to neutralize fingerprints while preserving functional content. |
| `compute_doc_tpr_fpr.py` | Computes document-level TPR and FPR as a function of the detection threshold m (number of matched semantics required out of k). |
| `compute_merged_plots.py` | Produces merged TPR/FPR and ROC plots comparing non-adversarial vs. adversarial (paraphrased) performance across all k values. |
| `plot_individual_roc.py` | Plots per-semantic ROC curves for non-adversarial (solid) and adversarial (dotted) conditions. |

### Results

| Path | Contents |
|---|---|
| `results/fpr0.01/` | Per-k evaluation JSONs and plots at 1% FPR threshold |
| `results/individual_semantics/` | Per-semantic evaluation JSONs |
| `results/eval_results_negative.json` | Classifier predictions on negative (no canary) documents |
| `rephrased_results/` | Same structure as `results/` but on adversarially paraphrased documents |
| `merged/` | Final merged ROC and TPR/FPR plots |
| `threshold_sweep.json` | Cached per-class thresholds at various FPR levels |

---

## `eval/`

High-level orchestration scripts and output figures.

### `scripts/`

| Script | Description |
|---|---|
| `run_all_1_semantics.sh` | Generates 1000 test documents for each of the 15 semantics individually (k=1). |
| `run_all_k_semantics.sh` | Generates test documents with k semantics for k ∈ {3, 5, 7, 9, 11, 13}. |
| `run_label_all.sh` | Labels all training data files with GPT-4o-mini via `label_dataset.py`. |
| `run_all_k_evals.sh` | Runs `eval_modernbert.py` for each k at FPR = 0.01 and saves results. |
| `run_individual_semantics_eval.sh` | Runs per-semantic evaluations. |
| `run_rephrase_one_semantic.sh` | Paraphrases the k-semantics test set (adversarial condition). |

### `figures/`

PDF figures including ROC curves (`roc_k*.pdf`), TPR/FPR curves (`tpr_fpr_k*.pdf`), combined plots, and lexical survival analysis.

---

## `speed_test/`

Benchmarks for canary **search engines** — how fast canary strings can be found in large corpora.

| File | Description |
|---|---|
| `search_test.py` | Core benchmark library. Implements `Engine1` (raw `str.find`) and `Engine2` (exact token-ID subsequence match, numpy-vectorised). Auto-detects text fields from JSON records of various shapes (HTML, plain text, conversational). |
| `run_experiments.py` | Sweeps both engines over configurable corpus sizes and number of searches. Saves CSV summaries to `results/`. |
| `speedtest.sh` | Shell script wrapping `run_experiments.py` with cluster data paths. |
| `results/` | CSV benchmark results and sampled corpus JSONL files by size (2k–13k docs). |

---

## End-to-End Workflow

All commands below should be run from the **repo root** (`agent-attribution/`) unless otherwise noted.

### Path Configuration

Most scripts resolve paths automatically relative to their own location — **no hardcoded paths need to be changed** as long as the repo structure is kept intact. The key resolved paths are:

| Variable in scripts | Resolved to |
|---|---|
| `_BASE_DIR` / `BASE_DIR` | repo root (`agent-attribution/`) |
| `DATA_DIR` | `web_agents/datasets/modernBERT_training_data/` |
| `_DEFAULT_OUTPUT_DIR` | `models/modernBERT_semantic_detector/` |
| `_DEFAULT_CHECKPOINT` | `models/modernBERT_semantic_detector/best_model.pt` |

The only external configuration required is an OpenAI API key in a `.env` file at the repo root (or set as an environment variable):

```bash
echo "OPENAI_API_KEY=sk-..." > agent-attribution/.env
```

### 1. Generate test datasets (requires OpenAI API key)

Inject k semantic patterns into negative HTML examples. Output goes to `datasets/modernBERT_testing_data/html_k_semantics/`.

```bash
# All k values (3, 5, 7, 9, 11, 13) — edit the loop in the script to change which k values to run
bash eval/scripts/run_all_k_semantics.sh

# Single semantic for k=1 per-semantic experiments
bash eval/scripts/run_all_1_semantics.sh

# Or call create_k_dataset.py directly for a single k
cd web_agents/semantic_canaries
python create_k_dataset.py \
    --input    ../datasets/modernBERT_testing_data/neg_test.json \
    --output   ../datasets/modernBERT_testing_data/html_k_semantics/5_semantics.json \
    --codebook ../datasets/semantic_canary_templates.json \
    --k 5 --max-items 1000 --workers 8
```

### 2. Label training data (requires OpenAI API key)

Label each HTML document with a binary vector over the 15 semantics. Output goes to `datasets/modernBERT_training_data/labeled/`.

```bash
bash eval/scripts/run_label_all.sh
```

### 3. Build the BERT training file

Assembles `formatted_bert_data.json` from the labeled JSONs and their source HTML.

```bash
cd web_agents/semantic_canaries
python build_bert_dataset.py
```

### 4. Fine-tune ModernBERT (GPU required)

Trains `answerdotai/ModernBERT-base` with 15 binary heads (masked BCE loss). **Training was run on an NVIDIA RTX Pro 6000 Blackwell GPU** (sm_120 architecture) using a dedicated conda environment (`blackwell-sm120`). The model is saved to `models/modernBERT_semantic_detector/best_model.pt`.

```bash
cd web_agents/semantic_canaries
python train_modernbert.py \
    --data_path  ../../web_agents/datasets/modernBERT_training_data/formatted_bert_data.json \
    --output_dir ../../models/modernBERT_semantic_detector \
    --epochs 6 --batch_size 8 --lr 2e-5 --max_length 8192
```

Default split: **80% train / 10% val / 10% test** (fixed seed=42).

To submit as a Slurm job on the Blackwell partition, see [`blackwell_job.sbatch`](../blackwell_job.sbatch) at the repo root for the environment setup (`blackwell-sm120` conda env, `rtx_pro_6000` partition).

### 5. Calibrate per-class thresholds

Computes per-semantic classification thresholds at a target FPR and saves to `threshold_sweep.json`.

```bash
cd web_agents/semantic_canaries
python threshold_sweep.py --target_fpr 0.01
# Add more FPR points without overwriting existing ones:
python threshold_sweep.py --target_fpr 0.005
```

### 6. Evaluate on positive test sets

Runs inference for each k, saving per-document predictions to `results/fpr0.01/k{k}.json`.

```bash
bash eval/scripts/run_all_k_evals.sh           # k ∈ {3,5,7,9,11,13}
bash eval/scripts/run_individual_semantics_eval.sh  # one file per semantic (k=1)
```

To run a single k directly:

```bash
cd web_agents/semantic_canaries
python eval_modernbert.py \
    --input_file ../../web_agents/datasets/modernBERT_testing_data/html_k_semantics/5_semantics.json \
    --fpr_target 0.01 \
    --output     results/fpr0.01/k5.json \
    --threshold_file threshold_sweep.json \
    --checkpoint ../../models/modernBERT_semantic_detector/best_model.pt
```

### 7. Adversarial paraphrasing (requires OpenAI API key)

Rewrites all k-semantics test pages with an LLM instructed to remove fingerprints. Output goes to `datasets/modernBERT_testing_data_adversarial/`.

```bash
bash eval/scripts/run_rephrase_one_semantic.sh
```

Then re-run step 6 pointing at the adversarial dataset and save results to `rephrased_results/`.

### 8. Compute document-level TPR/FPR and plots

```bash
cd web_agents/semantic_canaries
python compute_doc_tpr_fpr.py          # writes results/fpr0.01/doc_tpr_fpr_by_k.json + per-k plots
python compute_merged_plots.py         # merged non-adversarial vs adversarial ROC/TPR-FPR plots → merged/
python plot_individual_roc.py          # per-semantic ROC curves → merged/roc_individual_semantics.png
```

---

## Dependencies

Key packages: `transformers`, `torch`, `crawl4ai`, `beautifulsoup4`, `openai`, `tiktoken`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `tqdm`, `python-dotenv`.

An `OPENAI_API_KEY` environment variable (or `.env` file at the repo root) is required for all LLM-based scripts (dataset generation, labeling, paraphrasing).
