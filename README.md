# Agent Attribution 

This repository accompanies the paper **"Who Owns This Agent? Tracing AI Agents Back to Their Owners"**, submitted to USENIX Security.

All figures, charts, and tables in the paper — including the appendix — can be reproduced using this repository.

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
| [`communication_agents/`](communication_agents/) | Chat and forum agents (Qwen 2.5 7B + activation probe) |
| [`web_agents/`](web_agents/) | Web agents parsing canary-injected HTML (ModernBERT) |
| [`cyber_agents/`](cyber_agents/) | CTF-solving agents on canary-injected web challenges (ModernBERT, shared with web) |
| [`scalability_benchmarks/`](scalability_benchmarks/) | Datacenter GPU (H200 / B200 / B300) throughput benchmarks for Section 6.2 |

Each folder is self-contained and includes three reproduction tiers (see below).

---

## Reproduction Tiers

Every section folder supports three levels of reproducibility:

| Tier | Description | GPU Required |
|---|---|---|
| **(a) Data Visualization** | Regenerate all paper figures and tables from precommitted predictions and probe outputs | No |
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

# Clone — LFS objects download automatically
git clone https://github.com/rubychoc/agent-attribution.git
cd agent-attribution

# If LFS objects were not pulled automatically
git lfs pull
```

After cloning, extract the forum data for the communication agents section:

```bash
cd communication_agents
tar xzf forum.tar.gz   # → ./forum/{benign,malicious}/<scenario>/...
```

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

All experiments were run on an **NVIDIA RTX Pro 6000 Blackwell (96 GB)**.




