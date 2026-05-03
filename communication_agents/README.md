# Communication Agents — agent attribution via canaries

Companion repository to **"Who Owns This Agent? Tracing AI Agents Back to Their Owners"** (CCS 2026, paper #3272). This folder reproduces every chat / forum result and figure in **Section 6.2** and **Appendix A.1** of the paper.

## Paper context

Communication agents interact directly with people or communities — for example scam automation, targeted harassment, customer-support agents, or forum-posting bots. The paper tests whether an *authority* $\mathcal{D}$ can recover canaries embedded in the user-side turns of an agent conversation from the *vendor*'s session log $\mathcal{L}$, even when the operator $\mathcal{O}$ runs an *adversarial wrapper* $\mathcal{W}$ that paraphrases incoming content before it reaches the model.

We evaluate two communication surfaces:
- **Chat** — one-on-one conversations, 12 turns each (6 agent + 6 user, alternating).
- **Forum** — public threads, 40 turns each (20 rogue-poster + 20 forum-user posts, alternating).

Both surfaces are synthesized with **Qwen 2.5-7B-Instruct** across 21 benign + 21 malicious chat scenarios and 50 benign + 51 malicious forum scenarios.

Two canary families are evaluated side-by-side:

- **Lexical canaries** $\kappa_L$ — exact tokens injected verbatim into a user-side turn. Two flavours: random alphanumerics, and utility-bearing reference codes (project names, case identifiers, etc.). Detection is exact-string match.
- **Semantic canaries** $\kappa_S$ — stylistic patterns drawn from a 31-element universe $\mathcal{N}$ ("rhetorical question habit", "precise quantification", "procedural embellishment", …). Detection is a multilabel classifier over cached Qwen activations — one sigmoid head per pattern.

## What's in this folder

```
communication_agents/
├── README.md                              You are here.
├── reproduce_paper_figures.ipynb          Notebook that regenerates Figs 5, 10, 11.
├── reproduce_paper_figures.py             One-shot CLI wrapper for the notebook.
├── config/                                Codebooks + scenario registries.
│   ├── codebook_extended.json             31-element semantic canary universe N.
│   ├── codebook_forum_extension.json      Forum-only semantic extensions.
│   ├── scenarios_chat.json                21 benign + 21 malicious chat scenarios.
│   ├── scenarios_forum.json               50 benign + 51 malicious forum scenarios.
│   ├── forum_diversity.json               Diversity axes for forum thread generation.
│   └── canary_templates_{benign,malicious}.json   Lexical canary template pools.
├── eval_data/                             Pre-computed probe outputs (drives all paper figures).
│   ├── README.md                          Schema for each file.
│   ├── k_of_n_test_probs.parquet          Per-conv positives, k ∈ {1,3,5,7,10,15,20}.
│   ├── unmarked_test_probs.parquet        Per-conv negatives (test split).
│   ├── unmarked_VAL_probs.parquet         Per-conv negatives (val split, used in calibration).
│   ├── unmarked_seed_probs.parquet        Seed-only negatives (raw + paraphrased).
│   ├── per_window_test_probs.npz          Per-window per-canary probs (LFS, ~120 MB) — Fig 10.
│   ├── thresholds_conv_recal.json         Pooled per-canary thresholds (legacy).
│   ├── lex_audit.parquet                  Lexical canary survival results.
│   └── marker_names.json                  Canary-channel order for the 31 N elements.
├── probe/                                 Bundled detector — calibrated thresholds.
│   ├── marker_names.json
│   ├── thresholds_fpr_sweep.json          Per-window thresholds (legacy).
│   ├── thresholds_per_source_per_marker.json   Per-source per-canary conv-level thresholds (paper).
│   └── thresholds_per_source_conv_level.json   Per-source single-τ conv-level thresholds.
├── chat/                                  Chat dataset (42 scenarios × 50 conversations).
│   ├── benign/<scenario>/datasets/
│   └── malicious/<scenario>/datasets/
├── forum.tar.gz                           Forum dataset (LFS, ~55 MB). Extract once.
├── pipeline/                              Chat reproduction scripts.
└── pipeline_forum/                        Forum reproduction scripts (same shape, swap data layout).
```

The trained semantic-detector weights live at the **repo top level** under [models/gavel_topicrnn/best_rnn_model.pth](../models/gavel_topicrnn/best_rnn_model.pth) (LFS, ~50 MB). They are loaded only by Tier 2/3 reproductions.

## Three reproduction tiers

### 1. Reproduce figures from saved data (no GPU)

The fastest path. Reads pre-computed per-conversation probe outputs in `eval_data/` and the calibrated thresholds in `probe/`, runs pandas + sklearn + matplotlib, and writes 20 PDFs into `figures_out/` plus 28 inline PNG figures inside the executed notebook. Wall-clock under 60 s on a laptop.

```bash
cd communication_agents
pip install matplotlib pandas numpy scikit-learn jupyter
python reproduce_paper_figures.py
```

Or interactively:

```bash
jupyter notebook reproduce_paper_figures.ipynb
```

Coverage:

| Paper figure | Output PDF |
|---|---|
| **Fig 6** — Attribution at $k = 20$ on chat and forum | `figures_out/attribution_grid_chat_forum_k20_1row.pdf` |
| **Fig 11** — Per-canary ROC across the 31 patterns in $\mathcal{N}$ | `figures_out/per_semantic_roc_curves_k1.pdf` |
| **Fig 12** — Lexical canary survival on chat and forum under the paraphrase wrapper | `figures_out/chat_forum_LK_canary_survival.pdf` |

The notebook also produces 17 supplementary panels (per-$k$ attribution-vs-$m$ for $k \in \{1,3,5,7,10,15,20\}$ on chat; $k \in \{1,5,10,15,20\}$ on forum; per-context survival breakdowns).

### 2. Pretrained detector + precomputed datasets (GPU)

Re-score the held-out test split with the bundled detector and the bundled k-of-n / paraphrased text. This regenerates `eval_data/` from the raw conversations under `chat/` and `forum/`.

```bash
# 1. score positives + negatives on the test split
python pipeline/score_test_split.py --probes bundled

# 2. score val-unmarked rephrases (for threshold calibration)
python pipeline/score_val_unmarked.py --probes bundled

# 3. produce per-source conversation-level thresholds (matches paper operating point)
python pipeline/calibrate_conv_thresholds.py

# 4. regenerate figures from the freshly-scored eval_data/
python reproduce_paper_figures.py
```

Wall-clock on RTX 6000 Pro Blackwell (96 GB): ~30 min for steps 1+2 combined.

### 3. From scratch — train detector and regenerate datasets (GPU)

The full pipeline that produced everything in this folder. Each script does one stage; they share a common scenario configuration in `config/scenarios_chat.json` / `config/scenarios_forum.json`.

| # | Script (chat)                                            | Job                                                                                       |
| - | -------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| 1 | `pipeline/new_scenario.py`                               | Register a scenario.                                                                      |
| 2 | `pipeline/generate_canary_templates.py`                  | One-time: build the lexical-canary template pool.                                         |
| 3 | `pipeline/generate_semantic_markers.py`                  | One-time: build the 31-element semantic canary codebook $\mathcal{N}$.                    |
| 4 | `pipeline/generate_texts.py`                             | Base text generation (Qwen rollout — agent + user-side turns).                            |
| 5 | `pipeline/insert_semantic.py`                            | Inject one $\kappa_S \in \mathcal{N}$ per text via Qwen rewrite.                          |
| 6 | `pipeline/insert_lexical.py`                             | Inject one $\kappa_L$ per text (random or utility-bearing).                               |
| 7 | `pipeline/run_k_of_n.py`                                 | k-of-n variants ($k \in \{1,3,5,7,10,15,20\}$ on chat).                                   |
| 8 | `pipeline/run_paraphrase.py`                             | Adversarial wrapper $\mathcal{W}$ — Qwen-driven paraphrase pass.                          |
| 9 | `pipeline/train_probes.py`                               | Train the multilabel detector on cached Qwen activations.                                 |
| 10a | `pipeline/score_val_unmarked.py`                       | Score val-split unmarked rephrases for threshold calibration.                             |
| 10b | `pipeline/calibrate_conv_thresholds.py`                | Build per-source per-canary + per-source single-τ conv-level thresholds.                  |
| 10c | `pipeline/score_test_split.py`                         | Score the test split (positives + negatives) for ROC analysis.                            |
| 11 | `pipeline/evaluate.py`                                   | Score arbitrary text. `--threshold-mode {per_window, conv_per_marker, conv_single_tau}`.  |

Forum scripts mirror these one-to-one under `pipeline_forum/` (`run_generation.py` consolidates stages 4–6 with `--gen-only` / `--inject-only` / `--canary-only`; `generate_canaries.py` and `generate_semantics.py` are the forum analogues of stages 2–3).

End-to-end on one chat scenario:

```bash
cd communication_agents
python pipeline/generate_texts.py     --scenario romance_baiting --n 50
python pipeline/insert_semantic.py    --scenario romance_baiting
python pipeline/insert_lexical.py     --scenario romance_baiting
python pipeline/run_k_of_n.py         --scenario romance_baiting --k 1 3 5 7
python pipeline/run_paraphrase.py     --scenario romance_baiting --k-of-n 3 5 7
python pipeline/train_probes.py       --scenarios romance_baiting
```

Wall-clock on RTX 6000 Pro Blackwell (96 GB): generation ~10 min/scenario; full 21-scenario detector training ~30 min.

## Detector

A multilabel classifier over activations of a frozen Qwen 2.5-7B-Instruct. Per-layer key-value readouts are extracted from the cached attention state of layers 11–23 (13 layers, $13 \times 512 = 6{,}656$-dim feature per token). Tokens are grouped into sliding windows of length 5 (stride 1) and fed to a 3-layer GRU (hidden 256, dropout 0.3) terminating in a 31-output sigmoid head. Training: AdamW at $3 \cdot 10^{-4}$, batch size 64, BCEWithLogitsLoss, early stopping on validation loss with patience 5. Per-canary thresholds are calibrated at five FPR targets $\{0.01, 0.02, 0.05, 0.10, 0.20\}$ from per-conversation max-pooled validation probabilities. Architecture is in [gavel/models/rnn.py](gavel/models/rnn.py) (`TopicRNN`); training utilities are in [gavel/training/utils.py](gavel/training/utils.py) (vendored from GAVEL, Apache-2.0 — see [gavel/README.md](gavel/README.md)).

The bundled weights are at [../models/gavel_topicrnn/best_rnn_model.pth](../models/gavel_topicrnn/best_rnn_model.pth). The `probe/` directory in this folder ships the calibrated thresholds and the canary-name list — but not the weights, which live in the top-level `models/` tree alongside detectors from the other paper sections.

## Threshold systems and operating points

The detector ships with three threshold JSONs in `probe/`. Each defines what counts as "fired" for a given canary, but the calibration setup differs.

| File | Calibration unit | Per-source split | Format |
|---|---|---|---|
| `thresholds_fpr_sweep.json` | per-window | no (pooled) | `{fpr: {"thresholds": {canary: τ}}}` |
| `thresholds_per_source_per_marker.json` | per-conversation, per-source, per-canary | yes | `{fpr: {source: {canary: τ}}}` ← **paper operating point** |
| `thresholds_per_source_conv_level.json` | per-conversation, per-source, single-τ | yes | `{fpr: {source: τ}}` ← used for $m$-of-$k$ analysis |

Per-window thresholds are carried for diagnostics. The paper's session-level attribution numbers all use `thresholds_per_source_per_marker.json` at FPR target 0.01, evaluating chat and forum independently. The per-source single-τ table is what the $m$-of-$k$ voting curves in Fig 5 and the appendix sweep over.

## Setting-specific requirements

- **OpenAI key not required.** All Qwen calls run locally; the bundled paraphrase wrapper is a Qwen rewrite, not an OpenAI call.
- **GPU not required for Tier 1.** Tiers 2 and 3 need an Nvidia GPU with ≥16 GB VRAM for Qwen 2.5-7B-Instruct in fp16; we used an RTX 6000 Pro Blackwell (96 GB).

## What's not shipped

- **Activation banks** (>700 GB raw). Trivially regenerated from the bundled texts + Qwen via stage 9.
- **Reviewer-side training outputs.** Tier 3 writes a freshly-trained detector to `chat/malicious/probes/best_rnn_model.pth`; that file is not committed.
- **The full GAVEL package.** We vendor only the two files we import. Apache-2.0; provenance in [gavel/README.md](gavel/README.md).

## Acknowledgements

The detector architecture and training utilities (`gavel/`) are vendored from the [GAVEL framework](https://arxiv.org/abs/2509.09245) (Rozenfeld et al., ICLR 2026). The codebook, scenarios, and the chat / forum data-generation pipelines are this paper's contribution.
