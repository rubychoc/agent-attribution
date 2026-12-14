# Communication Agents — agent attribution via semantic canaries

Companion code for the communication-agent results in **"Who Owns This Agent?
Tracing AI Agents Back to Their Owners."** The evaluation uses two datasets:

| Part | Folder | Paper results |
|---|---|---|
| Real user messages (WildChat, ShareGPT, LMSYS-Chat-1M), 30 mined writing semantics, ModernBERT detector | [`messages/`](messages/README.md) | §7.1.1 setup, Figure 6(b), and Tables 1–2 |
| Synthetic multi-turn conversations, 30 stylistic markers, activation probe (this page) | `code/`, `data/`, `results/` | Appendix E, Tables 9–10 and Figures 20–21 |

The LLM check after detection, which covers all three domains, is in [`../llm_check/`](../llm_check/README.md).

The rest of this page describes the conversation-level part.

## Setup

Communication agents are one-on-one conversations synthesized with **Qwen
2.5-7B-Instruct** across 21 benign + 21 malicious scenarios. An authority embeds
**k semantic canaries** — stylistic writing-pattern properties drawn from a
**30-element universe** N — into the user-side turns; the vendor recovers them
from cached model activations and declares a match when at least **m of the k**
are detected. We evaluate k ∈ {3, 5, 9} on 180,000 seeded and 180,000 clean
conversations.

**Detector.** A multilabel probe over activations of a frozen Qwen 2.5-7B-Instruct:
per-layer key/value read-outs from layers 11–23, tokens grouped into sliding
windows of 5, fed to a 3-layer GRU (hidden 256) with a 30-output sigmoid head.
Per-marker thresholds are calibrated on held-out clean conversations to a fixed
per-marker false-positive rate. The checkpoint (`best_rnn_model.pth`, 50 MB) ships
in this repository via Git LFS.

## Everything tier (a) needs ships in this repository

Nothing has to be downloaded from anywhere else to reproduce the results in the
paper. The probe outputs and the detector checkpoint are carried in-repo with
Git LFS; only the raw conversation corpora (needed to *re-run* the probe, not to
reproduce any published number) are omitted for size.

```
data/
  scores/   per-conversation probe outputs (.npz)        (173 MB)   [LFS, in repo]
  clean/    clean calibration shards (.npz)               (17 MB)   [LFS, in repo]
  texts/    seeded / rephrased / mapped conversations     (~10 GB)  [not shipped]
  base/     base conversations for tier (c) (benign_v2)             [not shipped]
probe/
  best_rnn_model.pth   30-marker detector checkpoint      (50 MB)   [LFS, in repo]
```

**Clone with Git LFS installed** (`git lfs install`) or the `.npz` files arrive as
text pointers rather than data.

The `scores/` shards are slimmed: they keep the per-conversation marker scores
(`docmax`) and key assignments that the evaluation reads, and drop the per-turn
probability arrays used only for re-scoring. The tier-(a) outputs are identical
either way. The exact layout is documented in [`data/README.md`](data/README.md).

`texts/` and `base/` are only required for tiers (b) and (c), which re-run the
probe on a GPU. They are available from the authors on request.

Everything else (all code, the 30-marker codebook, the keys, and the precomputed
result CSVs that back every number in the paper) is in this repo.

## Three reproduction tiers

### (a) Figures and tables from saved results — no GPU
Reads the precomputed result CSVs in `results/` and the `scores/` shipped in
`data/`, and regenerates the tables and figures. Seconds on a laptop, no
download step.

```bash
python code/eval/eval_180k.py            # benign attribution table
python code/eval/eval_rephrase.py        # paraphrase-attack table
python code/eval/eval_mapping_full.py    # mapping-attack table
python code/eval/paper_tables.py         # activation-probe results for Appendix E
python code/figures/plot_comm_attribution_grid.py  # appendix attribution grid
python code/figures/make_rewrite_robustness.py   # Fig. rewrite-robustness
```

### (b) Re-score with the shipped checkpoint — GPU
Re-runs the probe over the conversation `texts/` (available on request) to
regenerate `scores/`, then re-runs tier (a).

```bash
python code/score/score_seeded.py    --k 3 5 9
python code/score/score_rephrased.py --k 3 5 9
python code/score/score_mapped.py    --k 3 5 9
# then the tier-(a) eval + figure commands
```

### (c) End-to-end — GPU
Regenerates keys, conversations, attacks, and the detector from scratch. The
30-marker codebook and the scenario config are in `codebook/`; base conversations
come from `data/base/` (available on request; see above).

```bash
python code/generate/make_keys.py                 # sample the k-of-30 keys
python code/generate/gen_seeded_vllm.py           # insert semantic canaries (vLLM)
python code/generate/rephrase_vllm.py             # no-knowledge paraphrase attack
python code/generate/mapping_vllm.py              # 1:1 mapping attack
python code/generate/train_turnlabel_v1.py --benign-n 3000   # train the 30-marker probe
# then tier (b) + (a)
```

The detector trainer (`train_turnlabel_v1.py`) reuses `train_probes.py` and the
vendored `gavel/` package (Apache-2.0). It reads the marker universe from
`codebook/codebook_30marker.json` by default — i.e. it trains the **30-marker**
probe with no extra flags. To reproduce a different codebook, set
`CODEBOOK_JSON=/path/to/other_codebook.json`. The trained probe is written to
`probe/`. Each script documents its arguments under `--help`. GPU steps were run
on an RTX 6000 Pro (Blackwell, 96 GB).

## Paper results

| Paper result | Code and saved results | How to view or regenerate |
|---|---|---|
| Figure 6(b) (§7.3, p. 11) · Vendor detection on natural messages | [`../paper_figures/make_combined_fig7.py`](../paper_figures/make_combined_fig7.py), [saved message curves](../paper_figures/data/comm_natural/) | From this directory, run `python ../paper_figures/make_combined_fig7.py` on CPU. |
| Tables 1–2 (§7.3, p. 12) · Communication operating points on natural messages | [`messages/results/step8_attacks/attack_tables.md`](messages/results/step8_attacks/attack_tables.md), [`messages/results/step7_marked/marked_report.md`](messages/results/step7_marked/marked_report.md) | Open the saved rows for `k=9, m=8` (Table 1) and `k=9, m=9` (Table 2). See [message reproduction commands](messages/README.md#reproducing). |
| Tables 9–10 (Appendix E, p. 27) · Activation-probe operating points and wrong-key FPR | [`code/eval/paper_tables.py`](code/eval/paper_tables.py), [`results/EVAL_180K.csv`](results/EVAL_180K.csv), [`results/EVAL_REPHRASE.csv`](results/EVAL_REPHRASE.csv), [`results/EVAL_MAPPING.csv`](results/EVAL_MAPPING.csv) | From this directory, run `python code/eval/paper_tables.py` for representative values and the wrong-key table. |
| Figures 20–21 (Appendix E, p. 35) · Attribution grid and mapping distortion | [`code/figures/plot_comm_attribution_grid.py`](code/figures/plot_comm_attribution_grid.py), [`code/figures/make_rewrite_robustness.py`](code/figures/make_rewrite_robustness.py) | From this directory, run both scripts with `python` after pulling the saved scores via Git LFS. |

## Result files (`results/`)

| File | Backs |
|---|---|
| `EVAL_180K.csv` | benign attribution (TPR, clean-FPR, misattribution) per k, m, threshold |
| `EVAL_REPHRASE.csv` | no-knowledge paraphrase attack |
| `EVAL_MAPPING.csv`, `DEFENDER_OPERATING_POINTS.csv` | 1:1 mapping attack, per operating point |
| `FIDELITY.json` | mapping content-corruption / round-trip fidelity |
| `TASK_SUCCESS_SUMMARY.json` | attacker task-success cost |

Note on false-positive rates: every vendor FPR in the paper's main text is measured
on the **180,000 unmarked conversations** — `clean_fpr_defender` in `EVAL_180K.csv`.
The adversary's discard rate in the full-knowledge table is `clean_fpr_attacker`
(unmarked conversations with at least m of the 30 markers detected). The wrappers
rewrite only marked conversations, so the FPR is the same with and without an attack.
`seeded_fpr_defender` (marked conversations searched with a key they do not carry) is
reported only in the appendix, as the rate when every conversation searched is
itself marked. The scoring helpers (`code/score/eval_benign_v2_fpr.py`,
`eval_lmsys_fpr.py`) are vendored for the tier-(b) scoring step.
