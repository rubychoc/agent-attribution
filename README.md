# Agent Attribution 

This repository accompanies the paper **"Who Owns This Agent? Tracing AI Agents Back to Their Owners"**, submitted to USENIX Security.

The [paper results index](#paper-results-index) maps the main evaluation figures and tables to their code and saved results.

---

## Overview

We study how an operator can embed attributable signals (*canaries*) into agent-visible content and which allows the Vendor to recover the canaries in order to identify which account is running the operation. Two canary families are studied:

- **Lexical canaries (L):** unique tokens (UUIDs, fake citations, hidden HTML, zero-width Unicode) inserted into content. Detection is exact string match.
- **Semantic canaries (S):** stylistic or design patterns embedded in text or HTML. Detection uses lightweight learned probes on the agent's outputs or activations.

The paper evaluates this in three distinct agent deployment settings, each corresponding to a folder in this repo. The paper's Evaluation section (§7) is organized by adversary knowledge, not by domain, so results for each setting are spread across its benign- and malicious-operator subsections rather than living in one place — see each folder's own README for exactly which figure or table each script produces.

---

## Repository Structure

| Folder | Setting |
|---|---|
| [`communication_agents/`](communication_agents/) | Communication-agent results in Tables 1 and 2 |
| [`web_agents/`](web_agents/) | Web agents parsing canary-injected HTML (ModernBERT) |
| [`cyber_agents/`](cyber_agents/) | CTF-solving agents on canary-injected web challenges (ModernBERT, shared with web) |
| [`scalability_benchmarks/`](scalability_benchmarks/) | Datacenter GPU (H200 / B200 / B300) throughput benchmarks for Section 6.2 |

## Paper results index

Figure and table numbers follow the submitted PDF. Commands in this table start from the repository root.

| Paper result | Code and saved results | How to view or regenerate |
|---|---|---|
| Detector throughput (§6.2, p. 9) · Activation probe and ModernBERT | [`scalability_benchmarks/summarize.py`](scalability_benchmarks/summarize.py), [timing inputs and results](scalability_benchmarks/README.md) | Run `python scalability_benchmarks/summarize.py` to print the saved timings by GPU. |
| Figure 5 (§7.2, p. 11) · Web lexical-canary survival | [`web_agents/eval/preprocessing_experiment_results.ipynb`](web_agents/eval/preprocessing_experiment_results.ipynb) | Run all notebook cells or open [the saved plot](web_agents/eval/figures/top_canary_types_mean_all_profiles.pdf). |
| Figure 6 (§7.3, p. 11) · Vendor detection across all three settings | [`paper_figures/make_combined_fig7.py`](paper_figures/make_combined_fig7.py) | Run `python paper_figures/make_combined_fig7.py` on CPU. The output is `paper_figures/vendor_detection_combined.pdf`. |
| Tables 1–2 (§7.3, p. 12) · Selected operating points and dropping | [Web results](web_agents/semantic_canaries/results/submitted/README.md), [message results](communication_agents/messages/README.md#paper-results), [cyber results](cyber_agents/README.md#where-each-paper-artefact-comes-from) | Open the per-setting results. The linked guides identify the inputs and analysis commands for each row. |
| Table 2 (§7.4) · Web task completion and attribution | [`web_agents/task_completion/v2/s500_analyze.py`](web_agents/task_completion/v2/s500_analyze.py), [saved web evaluation](web_agents/task_completion/README.md) | Run `python3 web_agents/task_completion/v2/s500_analyze.py --from-saved-corpus` on CPU to verify all Table 2 (`n=129` verified, `n=500` unmarked dropping) and Supplementary §5 numbers from shipped scores; for fresh 194k corpus FPRs, follow the [GPU scoring instructions](web_agents/task_completion/README.md#reproduction). |
| Figure 7 (§7.4, p. 13) · Cyber lexical placement and solve rates | [`cyber_agents/eval/scripts/shared/plot_location_matters.py`](cyber_agents/eval/scripts/shared/plot_location_matters.py), [saved placement data](cyber_agents/eval/experiments/location_matters/data/reach_per_slot.csv) | Run `cd cyber_agents && python eval/scripts/shared/plot_location_matters.py` on CPU. |

The post-detection verification numbers in §7.3 (p. 12) come from the
[three setting reports in `llm_check/`](llm_check/README.md). Figure 9
(Appendix C, p. 22) supplies the lexical search timings cited in §6.2. See
[`web_agents/eval/plot_speedtest.ipynb`](web_agents/eval/plot_speedtest.ipynb).

---

## Reproduction Tiers

Every section folder supports three levels of reproducibility:

| Tier | Description | GPU Required |
|---|---|---|
| **(a) Data Visualization** | Read saved results and regenerate plots or tables with the inputs documented in each setting | No |
| **(b) Inference and Evaluation with pretrained models + precomputed datasets** | Re-run classifier/probe inference using the shipped model checkpoint and datasets | Yes |
| **(c) End-to-End Training** | Regenerate datasets, fine-tune models, run agents end-to-end | Yes |

See the README in each subfolder for the exact commands per tier.

---
## Cloning the Repository

Several large files (model checkpoints, datasets, trace bundles) are tracked with **Git LFS**. Install Git LFS before cloning:

```bash
# Install Git LFS (once per machine)
# macOS
brew install git-lfs
# Ubuntu / Debian
sudo apt-get install git-lfs
# Or download from https://git-lfs.com

git lfs install

GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/rubychoc/agent-attribution.git
cd agent-attribution

# Fetch the other large files. See Common Crawl data below for the corpus.
git lfs pull --exclude="web_agents/datasets/semantic_canaries/corpus/*"
```

## Common Crawl data

**Exact evaluation corpus.** Download `chunk_000000.jsonl.gz` through
`chunk_000019.jsonl.gz` from the artifact's Zenodo deposit and place them in
`web_agents/datasets/semantic_canaries/corpus/`. Keep the files compressed.
The Zenodo record link is pending. For Table 2 and Supplementary §5, follow the
[GPU scoring and analysis commands](web_agents/task_completion/README.md#reproduction).

**Upstream crawl.** The source is
[Common Crawl CC-MAIN-2024-10](https://commoncrawl.org/blog/february-march-2024-crawl-archive-now-available).
Download its [WARC file index](https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/warc.paths.gz)
from the public Common Crawl server:

```bash
curl -fLO https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/warc.paths.gz
gzip -dc warc.paths.gz > warc.paths
```

Each line is a path under `https://data.commoncrawl.org/`. To download a raw
archive, copy its path from the list and append it to that base URL. The index
covers the full crawl. Use the processed Zenodo shards for the paper's exact
page IDs and splits.

## Requirements

### Python Dependencies

Each section has its own dependency manifest. You can install with `uv`, `conda`, or `pip`:

**`cyber_agents/` (recommended: uv)**
```bash
# Tier (a) only — no GPU
uv sync

# Tier (b) / (c) — GPU + agent dependencies
uv sync --extra agent
```

**`communication_agents/` and `web_agents/`**
```bash
pip install torch transformers scikit-learn numpy pandas tqdm matplotlib seaborn
# or
conda install pytorch torchvision -c pytorch && pip install transformers scikit-learn pandas tqdm matplotlib seaborn
```

### OpenAI API Key

Certain Tier (b)/(c) experiments call GPT-4o-mini to generate or label data. An `OPENAI_API_KEY` environment variable is required for those steps. Each subfolder README flags exactly which scripts require it.

Affected scripts:
- `web_agents/semantic_canaries/pipeline/create_k_dataset.py` — plant k canaries in HTML test sets
- `web_agents/semantic_canaries/pipeline/label_dataset.py` — label training HTML
- `web_agents/semantic_canaries/paraphrase_html.py` — the two rephrasing adversaries
- `web_agents/lexical_canaries/crawl4ai_lm_extraction.py` — LM-based extraction
- `cyber_agents/dataset/generate_semantic_variants.py` — generate semantic HTML variants

### Hardware

The setting-specific guides describe the evaluation hardware, including an **NVIDIA RTX Pro 6000 Blackwell (96 GB)**. The [detector throughput benchmarks](scalability_benchmarks/README.md) list timings by GPU.




