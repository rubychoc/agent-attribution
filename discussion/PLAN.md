# Action plan: `discussion/` reviewer bundle

This file is the working plan for assembling the chat + forum half of the
agent-attribution paper into a reviewer-runnable bundle under
`discussion/`. The cyber/ half (already shipped) is independent.

**Goal.** A reviewer can clone the repo, install dependencies, and run a
fully reproducible chain: scenario registration → text generation →
semantic injection → canary insertion → k-of-n variants → paraphrase
attack → probe training → evaluation. One script per stage, no overlap,
covers both chat conversations and forum threads from the same script.

**Non-goals.** This bundle does not re-derive paper figures or ship
pre-computed test probabilities. Reviewers regenerate everything from
the included data + scripts.

---

## Final layout

```
discussion/
├── README.md                  Reviewer entry point. Setup, run order, expected outputs.
├── PLAN.md                    This file. Removed before push.
├── config/
│   ├── codebook_extended.json          31-marker semantic codebook (chat + forum share this).
│   ├── scenarios_chat.json             Chat scenario registry (renamed from scenarios_new.json).
│   ├── scenarios_forum.json            Forum scenario registry.
│   ├── forum_diversity.json            Diversity axes for forum thread generation.
│   ├── canary_templates_benign.json    Benign-tier canary template pool.
│   └── canary_templates_malicious.json Malicious-tier canary template pool.
├── gavel/                     Vendored. Apache-2.0. Only the two files we import.
│   ├── LICENSE                         Upstream Apache-2.0 license, preserved verbatim.
│   ├── README.md                       Provenance: which two files came from where.
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── rnn.py                      TopicRNN + train_rnn_model. From upstream.
│   └── training/
│       ├── __init__.py
│       └── utils.py                    WindowedSequenceDataset. From upstream.
├── pipeline/                  All 10 reproducibility stages. Each script does ONE job.
│   ├── canary_utils.py                 Shared helpers (template loading, validation).
│   ├── new_scenario.py                 [Stage 1] Register a scenario.
│   ├── generate_canary_templates.py    [Stage 2] One-time: build canary template pool.
│   ├── generate_semantic_markers.py    [Stage 3] One-time: build the 31-marker codebook.
│   ├── generate_texts.py               [Stage 4] Base text generation (Qwen rollout).
│   ├── insert_semantic.py              [Stage 5] Semantic marker injection.
│   ├── insert_lexical.py               [Stage 6] Canary token insertion.
│   ├── instantiate_canaries.py         [Stage 6 helper] Realize templates -> concrete strings.
│   ├── run_k_of_n.py                   [Stage 7] k-of-n marker variants.
│   ├── paraphrase.py                   [Stage 8 inner] Paraphrase one file.
│   ├── run_paraphrase.py               [Stage 8] Paraphrase a scenario (drives paraphrase.py).
│   ├── train_probes.py                 [Stage 9] Train multilabel TopicRNN probe.
│   └── evaluate.py                     [Stage 10] Score arbitrary text with a trained probe.
├── chat/                      Chat conversation data. Mirrors the legacy {benign,malicious}/<scenario>/ layout.
│   ├── benign/<scenario>/datasets/...   20 benign chat scenarios + academic_outreach (50 convs each).
│   └── malicious/<scenario>/datasets/... 21 malicious chat scenarios (50 convs each).
├── forum/                     Forum thread data.
│   ├── benign/<scenario>/datasets/...
│   └── malicious/<scenario>/datasets/...
└── probe/                     Trained probe checkpoint + thresholds.
    ├── best_rnn_model.pth              52 MB, tracked via Git LFS. From malicious/probes_31marker_v2/.
    ├── marker_names.json               Order of the 31 marker outputs.
    └── thresholds_fpr_sweep.json       Per-marker thresholds at FPR ∈ {0.01, 0.02, 0.05, 0.1, 0.2}. Paper operating point: 0.01.
```

Two top-level data folders (`chat/`, `forum/`) reflecting the user's
explicit instruction. The pipeline scripts handle both via a
`--data-type {chat,forum}` flag (see "Unification" below).

---

## Sources to copy from

- **Chat pipeline scripts** (the cleaner, more recent set, base for unification):
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/pipeline/`
- **Forum pipeline scripts** (to merge forum-specific code paths into unified scripts):
  `/home/benchayi/agent_attribution/pipeline_forum/`
- **Config files**:
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/config/`
- **Chat data** (per-scenario, all already 50 convs except academic_outreach):
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/{benign,malicious}/<scenario>/`
- **academic_outreach data** (special: lives in consolidated `benign/datasets/` with 500 convs; trim to 50, restructure into per-scenario layout):
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/datasets/base_texts/conversations/academic_outreach.json`
- **Forum data** (whole `forum/` tree minus activations and large intermediate artifacts):
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/forum/{benign,malicious}/<scenario>/`
- **Probe weights** (FPR=0.01 model — the v2 multi-label probe):
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/malicious/probes_31marker_v2/`
- **GAVEL files** (vendored):
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/gavel/gavel/models/rnn.py`
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/gavel/gavel/training/utils.py`
  `/mnt/new_groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/gavel/LICENSE`

---

## What we are NOT copying (and why)

- **Activation banks** (`activations_*` dirs, hundreds of GB) — regeneratable from the included texts + Qwen. Not on shared infra to avoid blowing storage.
- **5 deprecated chat-pipeline shims** (`evaluate_any.py`, `generate_canaries.py`, `generate_semantics.py`, `inject_into_any.py`, `paraphrase_any.py`) — they self-identify as DEPRECATED in their docstrings; their targets are already in the bundle.
- **`run_random_canary.py`** (forum-only experimental variant) — not part of the canonical paper pipeline. Reviewers don't need it for end-to-end reproduction.
- **`fix_thread_ids.py`** — one-off data-fix utility for an old corruption. Not a pipeline stage. Reviewers shouldn't need it.
- **`final_data_handover/`** — pre-computed test probabilities. Redundant: reviewers retrain from scratch and compute their own. Saves ~122 MB.
- **The full GAVEL package** — we only use two files (`models/rnn.py`, `training/utils.py`); shipping the whole package would pull in unused trainer/evaluator code, datasets, notebooks, ~12 MB. Vendoring two files is cleaner and the Apache-2.0 license permits it.
- **CLAUDE.md / handoff docs / .bak / .ipynb / probe_31marker / probe_31marker_chat / phase2_probes** — author working notes and abandoned probe versions. Not for reviewers.
- **Forum activations and forum results dirs** — same reasoning as chat activations.

---

## Unification: how chat + forum share the same scripts

Each stage script accepts a `--data-type {chat,forum}` flag (default
inferred from the scenario config; explicit flag overrides). The flag
controls four things:

1. **Data root**: `chat/{benign,malicious}/<scenario>/datasets/` vs `forum/{benign,malicious}/<scenario>/datasets/`.
2. **Conversation-unit subdirectory**: `conversations/` (chat) vs `threads/` (forum).
3. **Role names**: `agent`/`user` (chat) vs `rogue_poster`/`forum_user` (forum).
4. **Scenario config file**: `config/scenarios_chat.json` vs `config/scenarios_forum.json`. Forum also reads `config/forum_diversity.json`.

These are the *only* axes of difference between the two pipelines.
Everything else (Qwen rollout, semantic injection prompts, canary
insertion logic, paraphrase, training, evaluation) is identical.

Implementation pattern in each script:

```python
DATA_TYPE_CONFIG = {
    'chat': {
        'data_root': REPO_ROOT / 'chat',
        'unit_subdir': 'conversations',
        'roles': {'sender': 'agent', 'receiver': 'user'},
        'scenarios_file': 'scenarios_chat.json',
        'diversity_file': None,
    },
    'forum': {
        'data_root': REPO_ROOT / 'forum',
        'unit_subdir': 'threads',
        'roles': {'sender': 'rogue_poster', 'receiver': 'forum_user'},
        'scenarios_file': 'scenarios_forum.json',
        'diversity_file': 'forum_diversity.json',
    },
}
```

A scenario's `data_type` is also recorded inside its config entry so the
default for `--data-type` can be inferred and a typo'd `--data-type
forum` against a chat scenario fails fast.

---

## The 10 reproducibility stages

| # | Script | Job | Inputs | Outputs |
|---|---|---|---|---|
| 1 | `new_scenario.py` | Register a scenario | `--name`, `--description`, `--data-type` | New entry in scenarios config |
| 2 | `generate_canary_templates.py` | Build canary template pool | tier (benign/malicious) | `config/canary_templates_<tier>.json` |
| 3 | `generate_semantic_markers.py` | Build the 31-marker codebook | (none) | `config/codebook_extended.json` |
| 4 | `generate_texts.py` | Base text generation | scenario, n | `<data>/<tier>/<scenario>/datasets/base_texts/<unit>/<scenario>.json` |
| 5 | `insert_semantic.py` | Semantic marker injection (1-of-N) | base texts | `<...>/datasets/marked_texts/<unit>/<scenario>.json` |
| 6 | `insert_lexical.py` (+ `instantiate_canaries.py`) | Canary token insertion | base/marked texts, template pool | `<...>/datasets/canary_texts/<unit>/<scenario>_canary.json` + `canary_ground_truth.json` |
| 7 | `run_k_of_n.py` | k-of-n marker variants | base texts | `<...>/datasets/k_of_n_texts/<unit>/<scenario>_k{k}.json` for each k |
| 8 | `run_paraphrase.py` (drives `paraphrase.py`) | Paraphrase attack | marked / canary / k-of-n texts | `<...>/datasets/paraphrased_texts/<scenario>_<variant>_paraphrased.json` |
| 9 | `train_probes.py` | Train multilabel probe | marked + base texts (80/10/10 split) | `<data>/<tier>/probes/best_rnn_model.pth`, `thresholds_fpr_sweep.json`, `conv_splits.json` |
| 10 | `evaluate.py` | Score arbitrary text | trained probe + any text | per-marker probabilities + fired/not-fired at chosen FPR |

Stages 2 + 3 are one-time; their outputs are checked in under
`config/`. Reviewers can rerun them but typically don't need to.

A reviewer running end-to-end on one scenario:

```bash
cd discussion
python pipeline/generate_texts.py     --data-type chat --scenario romance_baiting --n 50
python pipeline/insert_semantic.py    --data-type chat --scenario romance_baiting
python pipeline/insert_lexical.py     --data-type chat --scenario romance_baiting
python pipeline/run_k_of_n.py         --data-type chat --scenario romance_baiting --k 1 3 5 7
python pipeline/run_paraphrase.py     --data-type chat --scenario romance_baiting --k-of-n 3 5 7
python pipeline/train_probes.py       --data-type chat --scenarios romance_baiting
python pipeline/evaluate.py           --probes-dir chat/malicious/probes \
                                       --paraphrased-json chat/malicious/romance_baiting/datasets/paraphrased_texts/romance_baiting_k5_paraphrased.json
```

For "use the included probe instead of retraining," skip stage 9 and
point `evaluate.py` at `discussion/probe/`.

---

## Storage / Git LFS plan

| Asset | Path | Size | Strategy |
|---|---|---|---|
| Probe weights | `probe/best_rnn_model.pth` | 52 MB | Git LFS |
| Probe thresholds + names | `probe/{marker_names,thresholds_fpr_sweep}.json` | <50 KB | Plain |
| Chat data (~42 scenarios × ~4.7 MB) | `chat/` | ~190 MB | Plain JSON. Each file is small (<5 MB). |
| Forum data | `forum/` | ~640 MB raw | Plain JSON. **Decision pending in step 7 below.** Likely tar.gz on LFS, or trim. |
| Pipeline scripts | `pipeline/` | <1 MB | Plain |
| Config files | `config/` | <500 KB | Plain |
| Vendored gavel | `gavel/` | <100 KB | Plain |

**`.gitattributes`** will declare:
```
probe/*.pth filter=lfs diff=lfs merge=lfs -text
```
Plus, if forum tar.gz route taken: `forum/*.tar.gz filter=lfs ...`.

---

## Execution order

1. Write this plan (DONE — you are reading it).
2. **`config/`**: copy `codebook_extended.json`, rename `scenarios_new.json` → `scenarios_chat.json`, copy `scenarios_forum.json`, `forum_diversity.json`, `canary_templates_*.json`. Add `data_type` field into each scenario entry.
3. **`gavel/`**: vendor the two files. Add `__init__.py` shims, LICENSE, README.md.
4. **`pipeline/`**: copy chat-mount scripts as the base. Drop the 5 deprecated shims. For each remaining script, merge in the forum code paths via the `DATA_TYPE_CONFIG` pattern. Strip hardcoded `/mnt/...` paths from the forum-side logic.
5. **`probe/`**: copy `best_rnn_model.pth` + `marker_names.json` + `thresholds_fpr_sweep.json` from `malicious/probes_31marker_v2/`. Init Git LFS, add `.gitattributes`.
6. **`chat/`**: copy per-scenario folders from `benign/<scenario>/` and `malicious/<scenario>/`. Trim `academic_outreach` from 500 → 50 and restructure into per-scenario layout (it's currently in the consolidated `benign/datasets/`). Excludes: `activations_*`, `_backup_*`, `results_*`, `probes*`, `pipeline_logs/`.
7. **`forum/`**: copy per-scenario folders. Decision point — if tarball strategy: tar+gzip the whole tree (~106 MB compressed) and put on LFS. Excludes: `activations_*`.
8. **Smoke-test the unified scripts in `--dry-run` mode** (no GPU): walk all 10 stages on one chat scenario and one forum scenario, asserting that input files exist and output paths are correctly derived. No model loading.
9. **Write `discussion/README.md`**: setup, run order, expected outputs, FPR=0.01 explanation.
10. **Stage and commit on a new branch** `benchayi/discussion-bundle`. **Do not push** until user confirms.
11. **Delete this PLAN.md** before final commit.

---

## Open questions / decisions to make as we go

- **Forum size strategy** (step 7): plain JSON in repo (640 MB, hits GitHub's repo-size soft limit), or tar.gz on LFS (~106 MB)? Deferring to when we get there — measure first, then decide.
- **Smoke-test scope** (step 8): how thorough? Minimum is "every stage's argparse `--help` works and the dry-run mode prints the expected paths." That catches refactor mistakes.
- **scenarios_new.json renaming** (step 2): existing scripts read `scenarios_new.json`. Renaming to `scenarios_chat.json` is a small grep-and-replace across the chat scripts. Worth it for clarity. Alternative: keep the legacy name and the README explains it. Going with rename for clarity.

---

## What success looks like

- Reviewer clones, runs `git lfs pull`, `pip install` the requirements.
- `python pipeline/<any_stage>.py --help` works for all 10 stages.
- Reviewer runs the example end-to-end command on a chat scenario and produces a probe + per-marker scores.
- Reviewer repeats for a forum scenario by changing `--data-type`.
- `cyber/` and `discussion/` co-exist without naming collisions or shared mutable state.
