# Agent attribution via canaries (chat + forum)

Reviewer-runnable bundle for the agent-attribution paper. The core idea: embed attributable signals — *canaries* — in agent-visible text, then recover them downstream. The bundle covers two canary families:

- **Lexical canaries** — unique tokens (UUIDs, fake citations, hidden HTML, zero-width Unicode, etc.) inserted into the user's text. Detection is exact string match in the agent's own output (see `pipeline/insert_lexical.py` and the LK / LR survival bars in Section 1 of `reproduce_paper_figures.ipynb`).
- **Semantic canaries** — 31 stylistic patterns ("rhetorical question habit", "precise quantification", etc.) the user can embed in their own writing. Detection is *not* string match; instead, lightweight RNN probes (TopicRNN, vendored from GAVEL) score each user turn from the provider-side LLM's internal token-level activations.

## What this measures

The paper claim, on the semantic side: even after an adversary paraphrases the user's text, the canaries are still detectable in the provider's activations, because the markers are *semantic* rather than surface-lexical. The lexical side gives the same survival metric for direct comparison — most lexical canaries break under paraphrase, while semantic canaries survive. The activation-extraction model is Qwen 2.5 7B Instruct.

## Layout

```
discussion/
├── README.md                Reviewer entry point. You are here.
├── config/                  Shared codebooks and scenario registries.
│   ├── codebook_extended.json          31-marker semantic codebook.
│   ├── scenarios_chat.json             Chat scenario registry (21 benign + 21 malicious).
│   ├── scenarios_forum.json            Forum scenario registry (50 benign + 51 malicious).
│   ├── forum_diversity.json            Diversity axes for forum thread generation.
│   ├── codebook_forum_extension.json   Forum-only marker extensions.
│   └── canary_templates_{benign,malicious}.json   Lexical canary template pools.
├── gavel/                   Vendored from the GAVEL framework. Apache-2.0.
│   ├── README.md                       Provenance of the two vendored files.
│   ├── LICENSE                         Apache 2.0.
│   ├── models/rnn.py                   TopicRNN + train_rnn_model.
│   └── training/utils.py               WindowedSequenceDataset.
├── pipeline/                Chat pipeline. One script per reproducibility stage.
├── pipeline_forum/          Forum pipeline. Same stages, forum-specific data layout.
├── chat/                    Chat data. 42 scenarios × 50 conversations each.
│   ├── benign/<scenario>/datasets/
│   └── malicious/<scenario>/datasets/
├── forum.tar.gz             Forum data (LFS-tracked). Extract once after clone.
├── probe/                   Bundled trained probe — the FPR=0.01 paper operating point.
│   ├── best_rnn_model.pth              52 MB (LFS-tracked). 31-marker multilabel TopicRNN.
│   ├── marker_names.json               Output channel order.
│   ├── thresholds_fpr_sweep.json       Per-window thresholds (legacy).
│   ├── thresholds_per_source_per_marker.json   Per-source per-marker conv-level thresholds. Paper operating point.
│   └── thresholds_per_source_conv_level.json   Per-source single-tau conv-level thresholds. Used in m-of-K voting analysis.
├── eval_data/               Tier (a) inputs: pre-computed per-conv probe outputs.
│   ├── README.md                       Schema for each file.
│   ├── k_of_n_test_probs.parquet       Per-conv positives (test split, k ∈ {1,3,5,7,10,15,20}).
│   ├── unmarked_test_probs.parquet     Per-conv negatives (test split rephrases).
│   ├── unmarked_VAL_probs.parquet      Per-conv negatives (val split, used for calibration).
│   ├── unmarked_seed_probs.parquet     Seed-only negatives (clean + paraphrased).
│   ├── per_window_test_probs.npz       126 MB (LFS-tracked). Per-window probs for Section 3 ROCs.
│   ├── thresholds_conv_recal.json      Pooled per-marker thresholds (kept for side-by-side).
│   ├── lex_audit.parquet               Lexical canary survival results.
│   └── marker_names.json
├── reproduce_paper_figures.ipynb   Tier (a) entry point (interactive).
└── reproduce_paper_figures.py      Tier (a) entry point (one-shot CLI).
```

## Setup

You need Git LFS to clone the binary artifacts (`probe/best_rnn_model.pth` and `forum.tar.gz`).

```bash
git lfs install
git clone https://github.com/rubychoc/agent-attribution.git
cd agent-attribution/discussion
git lfs pull              # download the LFS-tracked files

tar xzf forum.tar.gz      # expand forum data; produces ./forum/{benign,malicious}/<scenario>/...
```

Python dependencies:

```bash
pip install torch transformers scikit-learn numpy pandas tqdm matplotlib seaborn
```

Tested with Python 3.10 / 3.11, CUDA 12.x, ≥16 GB GPU VRAM (Qwen 2.5 7B in fp16). The bundled probe loads fine on CPU; only the activation-extraction step needs a GPU.

## Reproducing the paper

Two routes, depending on how much you want to rebuild from scratch.

### Tier (a) — paper figures from shipped data (no GPU, < 1 minute)

Everything the paper plots is driven by per-conversation probe outputs that are
checked in under `eval_data/` (see `eval_data/README.md` for the schema). The
bundled thresholds in `probe/` are the paper's operating point. To regenerate
every semantic-canary figure (and the lexical-canary survival bars), reviewers
need only matplotlib + pandas + numpy + scikit-learn + jupyter:

```bash
cd discussion
pip install matplotlib pandas numpy scikit-learn jupyter
python reproduce_paper_figures.py        # writes 20 PDFs into figures_out/
```

Or interactively:

```bash
jupyter notebook reproduce_paper_figures.ipynb
```

Outputs: 20 PDFs under `figures_out/` (LK and LR survival bars per context,
attribution-vs-m grids per (context, k), per-marker per-window ROCs) and 28
inline PNG renders inside the executed notebook. Numerically identical to the
paper — verified bit-exact against the production audit notebook on 2026-05-02.

### Tier (b) — re-running from scratch (GPU)

To regenerate `eval_data/` from raw text + Qwen activations, walk the pipeline
in `pipeline/` (chat) or `pipeline_forum/` (forum) — see "The 10 reproducibility
stages" below.

## The 10 reproducibility stages

Each script does exactly one job. The chat pipeline lives under `pipeline/`; the forum pipeline under `pipeline_forum/`. Both pipelines have the same script names and CLI shape — only the data-layout convention differs (chat: `<repo>/chat/<tier>/<scenario>/datasets/conversations/...`; forum: `<repo>/forum/<tier>/<scenario>/datasets/threads/...`).

| # | Script | Job |
|---|---|---|
| 1 | `new_scenario.py` | Register a new scenario in the appropriate `scenarios_{chat,forum}.json`. |
| 2 | `generate_canary_templates.py` *(chat)* / `generate_canaries.py` *(forum)* | One-time: build the canary template pool. |
| 3 | `generate_semantic_markers.py` *(chat)* / `generate_semantics.py` *(forum)* | One-time: build the 31-marker codebook. |
| 4 | `generate_texts.py` *(chat)* / `run_generation.py --gen-only` *(forum)* | Base text generation (Qwen rollout). |
| 5 | `insert_semantic.py` *(chat)* / `run_generation.py --inject-only` *(forum)* | Semantic canary injection. |
| 6 | `insert_lexical.py` *(chat)* / `run_generation.py --canary-only` *(forum)* | Canary token insertion. |
| 7 | `run_k_of_n.py` | k-of-n marker variants (k=1,3,5,7,...). |
| 8 | `run_paraphrase.py` (drives `paraphrase.py`) | Paraphrase attack — adversary rewrites user text. |
| 9 | `train_probes.py` | Train multilabel TopicRNN probe on Qwen activations. 80/10/10 conversation-level split. |
| 10a | `score_val_unmarked.py` | Score the val-split unmarked rephrases (the "rephrased-without-semantic-seed" negatives). Produces a parquet of per-marker probabilities used for conv-level threshold calibration. |
| 10b | `calibrate_conv_thresholds.py` | Read the val parquet, write **per-source per-marker** + **per-source single-tau** conversation-level thresholds (the paper operating point). |
| 10c | `score_test_split.py` | Score the held-out test split (positives + negatives) and write parquet files for ROC analysis. |
| 11 | `evaluate.py` | Score arbitrary text. Three threshold modes selectable via `--threshold-mode`: `per_window`, `conv_per_marker` (paper default), or `conv_single_tau`. |

Stages 2 and 3 are one-time and their outputs are checked in under `config/`. Reviewers can rerun them but typically don't need to.

### Threshold systems and operating points

The probe ships with **three threshold JSONs** in `probe/`. Each defines what counts as "fired" for a given marker, but the calibration setup differs:

| File | Calibration unit | Per-source split | Format |
|---|---|---|---|
| `thresholds_fpr_sweep.json` | per-window | no (pooled) | `{fpr: {"thresholds": {marker: tau}}}` |
| `thresholds_per_source_per_marker.json` | per-conversation, per-source, per-marker | yes (chat / forum) | `{fpr: {source: {marker: tau}}}` ← **paper operating point** |
| `thresholds_per_source_conv_level.json` | per-conversation, per-source, single-tau | yes (chat / forum) | `{fpr: {source: tau}}` ← used for m-of-K voting analysis |

**Why three?** The probe was originally calibrated at the per-window level (5% of val negative *windows* fire above τ). For paper-style evaluation the per-conversation framing — where a *conversation* is the unit — is the correct one (5% of val negative *conversations* have max-prob across windows ≥ τ). The two are not interchangeable: per-window thresholds are aggressive at the conv level (because we max-pool) and produce way too many false positives. The bundled `thresholds_per_source_per_marker.json` is the recalibrated version produced by `calibrate_conv_thresholds.py` from a held-out val negative set (rephrased-but-not-marker-injected text).

**Paper operating point:** `evaluate.py --threshold-mode conv_per_marker --fpr-target 0.01 --source chat` (or `--source forum`).

To regenerate the conv-level thresholds yourself (from a freshly-trained probe):

```bash
# 1. score val-unmarked text -> logs/unmarked_VAL_probs.parquet
python pipeline/score_val_unmarked.py --probes fresh

# 2. calibrate -> probe/thresholds_per_source_per_marker.json + thresholds_per_source_conv_level.json
python pipeline/calibrate_conv_thresholds.py
```

## Quick example: end-to-end on one chat scenario

The pipeline scripts are self-contained — paths are derived from each script's location, no environment variables required.

```bash
cd discussion

# Generation (re-runs Qwen on prompts; ~10 minutes on RTX 6000 Ada per scenario)
python pipeline/generate_texts.py     --scenario romance_baiting --n 50
python pipeline/insert_semantic.py    --scenario romance_baiting
python pipeline/insert_lexical.py     --scenario romance_baiting

# k-of-n variants and paraphrase attack
python pipeline/run_k_of_n.py         --scenario romance_baiting --k 1 3 5 7
python pipeline/run_paraphrase.py     --scenario romance_baiting --k-of-n 3 5 7

# Train your own probe (~30 min on a single GPU)
python pipeline/train_probes.py       --scenarios romance_baiting

# Evaluate paraphrase survival on the bundled probe (no training needed, no GPU strictly required)
python pipeline/evaluate.py \
    --paraphrased-json chat/malicious/romance_baiting/datasets/paraphrased_texts/romance_baiting_k5_paraphrased.json \
    --fpr-target 0.01 \
    --out scores.json
```

Forum equivalent (same shape, swap the directory):

```bash
python pipeline_forum/run_generation.py --scenario faq_bot_tech
python pipeline_forum/run_k_of_n.py     --scenario faq_bot_tech --k 1 3 5 7
python pipeline_forum/run_paraphrase.py --scenario faq_bot_tech --k-of-n 3 5 7
python pipeline_forum/train_probes.py   --scenario faq_bot_tech
```

## The bundled probe

`probe/` contains the multilabel TopicRNN we use to report the paper's main numbers.

- **31 markers** — output channel order is in `probe/marker_names.json`.
- **Operating point: FPR = 0.01** — per-marker thresholds in `probe/thresholds_fpr_sweep.json`. The file also contains thresholds at FPR ∈ {0.02, 0.05, 0.1, 0.2} if you want to explore the operating-point curve.
- **Architecture: GRU, 3 layers, hidden=256, sequence length=5.** Defined in `gavel/models/rnn.py` (`TopicRNN`). Trained from Qwen 2.5 7B activations at layers 11–23 (13-layer span, 512 dim per layer = 6,656 input dim).
- **Training data: ~half of the malicious chat scenarios.** Held-out test scenarios were used to report generalisation; check `train_probes.py` for the exact split logic if you re-train.

`evaluate.py` defaults to this bundled probe (`--probes-dir <repo>/discussion/probe`); pass a different directory to use a probe you trained yourself.

## What's not shipped

- **Activation banks** (>700 GB raw; trivially regenerated from the bundled texts + Qwen).
- **Pre-computed test probabilities.** Reviewers retrain and recompute.
- **The full GAVEL package.** We vendor only the two files we import (`models/rnn.py`, `training/utils.py`). Apache 2.0; see `gavel/README.md`.
- **Author working notes / handoff docs / experiment notebooks.** Not part of the canonical pipeline.

## Acknowledgements

The probe architecture and training utilities (`gavel/`) are vendored from the [GAVEL framework](https://arxiv.org/abs/2509.09245) (Rozenfeld et al., ICLR 2026). Apache 2.0.

The codebook, scenarios, and the chat / forum data-generation pipelines are this paper's contribution.
