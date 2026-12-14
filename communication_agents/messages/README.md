# Communication agents: semantic canaries in real user messages

This folder produces the communication results of the main text (setup in Sec. "Communication Agents", the
communication panels of the vendor-detection figure, and the communication rows of both operating-point tables).

- **Data:** real user messages from WildChat-1M, ShareGPT and LMSYS-Chat-1M, split into disjoint discover / rate /
  train / calib / test pools. The 98,778 messages of `test_unmarked` are the unmarked negatives.
- **Universe:** 30 writing semantics mined from natural messages. Each one occurs in 4-30% of messages in every
  source (`results/universe30_final.json`; definitions in `results/r2/candidates_r2.json`).
- **Detector:** a 30-head ModernBERT classifier trained on natural messages labelled by Qwen3-32B. Per-semantic
  thresholds are set on the calib split only, at 30 / 10 / 5 / 1% false-positive targets.
- **Marking:** k in {5, 7, 9} semantics are planted into held-out messages with Qwen3-32B. A rewrite is kept only if
  the labeller confirms every planted semantic.
- **Attacks:** no-knowledge rephrasing and partial-knowledge mapping (Qwen2.5-7B-Instruct attacker, same prompts as
  the conversation-level evaluation in `../code/generate/`), the attempted reversal, and the damage measures.

## Pipeline

| Step | Code | Jobs | Output |
|---|---|---|---|
| 0 Pool and split messages | `step0_pool.py`, `step0_lmsys.py` | `step0_*.sh` | `workdir/data/splits/` |
| 1-2 Discovery round 1: open coding, merge, labelling, rates | `step1_*.py`, `step2_*.py` | `step1_*.sh`, `step2_*.sh` | `results/rates.*`, `results/candidates.*` |
| 3 Discovery round 2 and universe selection | `step3_*.py`, `tradeoff.py` | `step3_*.sh` | `results/r2/`, `results/universe30_final.json` |
| 4 Natural labels for train/calib | `s4_natlabel.py`, `s4_assemble.py` | `s4_*.sh` | `results/step4/` |
| 5 Train detector, thresholds on calib | `s5_train.py`, `s5_score.py`, `s5_calib_report.py` | `s5_*.sh` | `results/step5/`, `workdir/step5/` |
| 6 Unmarked test: vendor false matches, adversary drop rate | `s6_eval_unmarked.py` | `s6_*.sh` | `results/step6/` |
| 7 Marked test: plant k semantics, catch rate | `s7_*.py` (`s4_plant.py` holds the planting prompts) | `s7_*.sh` | `results/step7_marked/` |
| 8 Rephrasing and mapping attacks | `s8_attack_*.py` | `s8_*.sh` | `results/step8_attacks/` |
| Figures | `plot_paper_panels.py`, `plot_grids.py`, `plot_rephrase.py` | | `results/step6/figs/` |

Paper tables: the naive / rephrase / mapping operating points are in `results/step8_attacks/attack_report.md`;
the full-knowledge operating point is in `results/step7_marked/marked_report.md` and `results/step6/test_unmarked_report.md`.

## What ships

```
results/                 every report, metric file, threshold file and figure above
workdir/
  data/splits_ids/       per-split message IDs (source, conversation id, group); no message text
  step5/                 chosen detector checkpoint (runs/run2/best, ModernBERT, 599 MB) [LFS], thresholds, calib scores
  step6/scores/          detector scores for the 98,778 unmarked test messages [LFS]
  step7_marked/          scores of the marked messages and their originals [LFS]; per-message keys (no text)
  step8_attacks/         scores after each attack [LFS]; per-message attack metadata (no text)
```

The message texts are not redistributed: they come from WildChat-1M, ShareGPT and LMSYS-Chat-1M (LMSYS-Chat-1M is
gated and its licence does not allow redistribution). `step0_pool.py` and `step0_lmsys.py` rebuild the splits from
the public datasets, and `workdir/data/splits_ids/` lists the exact messages used. Clone with Git LFS installed.

## Paper results

- **Figure 6(b), §7.3, p. 11.** Run `python ../../paper_figures/make_combined_fig7.py` from this directory. It reads the [committed message curves](../../paper_figures/data/comm_natural/).
- **Table 1, §7.3, p. 12.** Open [`results/step8_attacks/attack_tables.md`](results/step8_attacks/attack_tables.md) for the `k=9, m=8` row at the 30% per-head cutoff. Rebuild this report with [`code/s8_attack_tables.py`](code/s8_attack_tables.py) as shown below.
- **Table 2, §7.3, p. 12.** Open [`results/step7_marked/marked_report.md`](results/step7_marked/marked_report.md) for `k=9, m=9` at the same cutoff. The unmarked false-match and discard rates are backed by [`code/s6_eval_unmarked.py`](code/s6_eval_unmarked.py).

## Reproducing

All scripts read and write under `workdir/` (override with `COMM_MSG_DATA`). Job scripts run from this folder and use
`PYQ` / `PYG` for the Python environments (vLLM 0.17 with transformers 4.57 for Qwen3-32B and ModernBERT;
transformers >= 5.1 for the Gemma-4 second labeller). Each job lists the resources it used in its header.

1. **Every table and figure of the main text from shipped files, no GPU** (`pip install numpy matplotlib`):
   ```bash
   gunzip -k workdir/data/splits_ids/test_unmarked.jsonl.gz
   mkdir -p workdir/step7_marked/datasets
   for f in workdir/step7_marked/datasets_ids/*.gz; do gunzip -c $f > workdir/step7_marked/datasets/$(basename $f .gz); done
   python code/s6_eval_unmarked.py --split workdir/data/splits_ids/test_unmarked.jsonl  # unmarked: vendor FPR, adversary drops
   python code/s7_marked_report.py                                                     # marked: TPR, full knowledge
   python code/s8_attack_tables.py                                                     # TPR under rephrasing / mapping
   python code/plot_paper_panels.py; python code/plot_grids.py; python code/plot_rephrase.py
   ```
   These reproduce `results/step6/test_unmarked_report.md`, `results/step7_marked/marked_report.md` and the TPR sweep
   of `results/step8_attacks/attack_report.md`. The text-damage measures in `attack_report.md` need the message texts.
2. **Re-score with the shipped detector, 1 GPU:** rebuild the message texts with step 0 (public datasets), then
   `jobs/s6_score.sh`. The marked and attacked texts are rebuilt by steps 7 and 8.
3. **End to end:** steps 0-8 in order (Qwen3-32B and Gemma-4-31B as labellers, one 96 GB GPU per task).
   Public datasets: `WILDCHAT_GLOB`, `SHAREGPT_JSON`, `LMSYS_DIR` point at local copies. Package versions: `requirements.txt`.
