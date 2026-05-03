# eval_data/ — pre-computed detector outputs (Tier 1 inputs)

Pre-computed per-conversation detector outputs and calibration inputs that drive
every paper figure in Section 6.2 / Appendix A.1. With these checked in, the entire
chat + forum semantic-canary attribution analysis can be regenerated in <60 seconds
on a laptop, with no GPU and no detector loading. See `../reproduce_paper_figures.py`.

## Files

| File | Size | Rows / shape | What it is |
|---|---|---|---|
| `k_of_n_test_probs.parquet` | 762 KB | per-conv × per-marker positives | Probe outputs on the **test split** k-of-n marked conversations (k ∈ {1, 3, 5, 7, 10, 15, 20} for chat; {1, 5, 10, 15, 20} for forum). Two probability columns: `prob_pre` (raw marked text), `prob_post` (paraphrased marked text). The TPR side of every paper figure. |
| `unmarked_test_probs.parquet` | 84 KB | per-conv × per-marker negatives | Probe outputs on the test split's **unmarked rephrases** — same conversations as the positives but with marker injection skipped. The "rephrase-of-marked" negative class. |
| `unmarked_VAL_probs.parquet` | 84 KB | per-conv × per-marker negatives | Same as above but on the **val split**. Used as input to `pipeline/calibrate_conv_thresholds.py` to compute per-source per-marker conv-level thresholds. |
| `unmarked_seed_probs.parquet` | 154 KB | per-conv × per-marker negatives | Probe outputs on **seed-only** unmarked text (the "rephrase-without-semantic-seed" negatives). Two columns: `prob` (raw seed text) and `prob_para` (paraphrased seed text). The cleaner FPR-baseline negative class — what the paper reports as the "non-adversarial" and "adversarial" FPR lines in attribution-vs-m grids. |
| `per_window_test_probs.npz` | 126 MB (LFS) | (n_windows, n_markers) | Per-window per-marker sigmoid outputs on the test split. Loaded by Section 3 of the notebook for per-marker per-window ROC + multilabel ROC overlay. |
| `thresholds_conv_recal.json` | 7.5 KB | {fpr: {marker: tau}} | Pooled per-marker conv-level thresholds (no source split). Legacy v2 calibration kept for side-by-side comparison with the paper's per-source thresholds. |
| `lex_audit.parquet` | 189 KB | per-canary detection results | Lexical canary survival: per (context, canary_kind, canary_type, phase) detection rates. Drives Section 1 of the notebook (LK / LR survival before vs. after paraphrase). `phase` ∈ {`original`, `para_loose`, `para_strict`}. |
| `marker_names.json` | 783 B | 31 strings | Output channel order for every probe-output array in this directory. Same as `../probe/marker_names.json`. |

## How these were produced

| File | Pipeline script |
|---|---|
| `k_of_n_test_probs.parquet`, `unmarked_test_probs.parquet` | `pipeline/score_test_split.py` |
| `unmarked_VAL_probs.parquet` | `pipeline/score_val_unmarked.py` |
| `unmarked_seed_probs.parquet` | The seed-rephrase pipeline writes per-scenario parquets; cell 40 of the notebook concatenates them into this consolidated file. |
| `per_window_test_probs.npz` | `pipeline/score_test_split.py` (during the same pass that writes `k_of_n_test_probs.parquet`) |
| `thresholds_conv_recal.json` | Earlier pooled-calibration variant; superseded by the per-source thresholds under `../probe/`. |
| `lex_audit.parquet` | The lexical-canary pipeline (`pipeline/insert_lexical.py` + paraphrase + grep). |
| `marker_names.json` | Mirror of `../probe/marker_names.json`. |

To regenerate `eval_data/` from raw text, see Tier 2 / Tier 3 in [../README.md](../README.md). To go straight from these files to paper figures, see [../reproduce_paper_figures.py](../reproduce_paper_figures.py).

## A note on Git LFS

`per_window_test_probs.npz` (126 MB) is tracked via Git LFS — it's over
GitHub's 100 MB hard limit for plain Git. If you cloned without LFS enabled,
the file in your working tree will be a one-line text pointer rather than the
actual array, and Section 3 of `../reproduce_paper_figures.ipynb` will fail
with `BadZipFile`. Fix:

```bash
git lfs install
git lfs pull
```

Sections 1 and 2 of the notebook (lexical-canary survival, voting ROC,
attribution-vs-m grids — about 17 of the 20 paper figures) read only the small
parquets and run fine without the LFS file.

## Schema notes

All parquets share these key columns:

- `source` ∈ {`chat`, `forum`} — the dataset half.
- `scen` — scenario name (e.g. `romance_baiting`, `crypto_recovery_scam`).
- `conv_id` — per-scenario conversation id.
- `marker` — one of the 31 marker names in `marker_names.json`.
- `prob` (or `prob_pre` / `prob_post` / `prob_para`) — sigmoid output of the
  probe on a per-conversation basis (per-window probabilities aggregated by
  max-pool across windows, then by max across the conversation's user turns).

`per_window_test_probs.npz` keeps three arrays:

- `probs` — (n_windows, n_markers), float32 sigmoid outputs.
- `labels` — (n_windows, n_markers), float32; 1 if the window came from a
  conversation marked with that marker, else 0.
- `markers` — (n_markers,) array of marker name strings.
