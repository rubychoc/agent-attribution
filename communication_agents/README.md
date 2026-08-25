# Communication Agents — agent attribution via semantic canaries

Companion code for the communication-agent results in **"Who Owns This Agent?
Tracing AI Agents Back to Their Owners."** This folder reproduces every
communication result and figure in the paper: benign attribution, the
no-knowledge paraphrase attack, the partial-knowledge 1:1 mapping attack, and the
full-knowledge count-rule analysis.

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
per-marker false-positive rate. The checkpoint (`best_rnn_model.pth`, 50 MB) is on
the artifact drive with the rest of the heavy data.

## Heavy data lives on the artifact drive

To keep the repository light, the bulk conversation corpora and per-conversation
probe outputs are hosted separately. Download and unpack them under `data/`:

```
data/
  scores/   per-conversation probe outputs (.npz)        (~1.4 GB)   [drive]
  texts/    seeded / rephrased / mapped conversations    (~4.3 GB)   [drive]
  clean/    clean calibration shards (.npz)              (~0.6 GB)   [drive]
  base/     base conversations for tier (c) (benign_v2)              [drive]
probe/
  best_rnn_model.pth   30-marker detector checkpoint     (~50 MB)   [drive]
```

The exact `data/` layout is documented in [`data/README.md`](data/README.md).

**Drive:** `<INSERT ANONYMIZED DRIVE LINK>`

Everything else (all code, the 30-marker codebook, the keys, and the precomputed
result CSVs that back every number in the paper) is in this repo.

## Three reproduction tiers

### (a) Figures and tables from saved results — no GPU
Reads the precomputed result CSVs in `results/` (and, for the per-m curves, the
`scores/` from the drive) and regenerates the figures. Seconds on a laptop.

```bash
python code/eval/eval_180k.py            # benign attribution table
python code/eval/eval_rephrase.py        # paraphrase-attack table
python code/eval/eval_mapping_full.py    # mapping-attack table
python code/figures/figures_reference.py         # attribution curves
python code/figures/make_rewrite_robustness.py   # Fig. rewrite-robustness
```

### (b) Re-score with the shipped checkpoint — GPU
Re-runs the probe over the conversation `texts/` (from the drive) to regenerate
`scores/`, then re-runs tier (a).

```bash
python code/score/score_seeded.py    --k 3 5 9
python code/score/score_rephrased.py --k 3 5 9
python code/score/score_mapped.py    --k 3 5 9
# then the tier-(a) eval + figure commands
```

### (c) End-to-end — GPU
Regenerates keys, conversations, attacks, and the detector from scratch. The
30-marker codebook and the scenario config are in `codebook/`; base conversations
come from `data/base/` (the drive).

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

## Paper figure → command

| Paper figure | Produced by |
|---|---|
| Communication attribution curves (clean / paraphrase) | `code/figures/figures_reference.py` |
| Rewrite-robustness (attribution survives + content corrupted) | `code/figures/make_rewrite_robustness.py` |
| Mapping / defender operating-point panels | `code/figures/plot_mapping.py`, `code/figures/plot_defender_view.py` |

## Result files (`results/`)

| File | Backs |
|---|---|
| `EVAL_180K.csv` | benign attribution (TPR, clean-FPR, misattribution) per k, m, threshold |
| `EVAL_REPHRASE.csv` | no-knowledge paraphrase attack |
| `EVAL_MAPPING.csv`, `DEFENDER_OPERATING_POINTS.csv` | 1:1 mapping attack, per operating point |
| `FIDELITY.json` | mapping content-corruption / round-trip fidelity |
| `TASK_SUCCESS_SUMMARY.json` | attacker task-success cost |

Note: the false-positive rates quoted in the *adversary* paragraphs (paraphrase and
mapping) are the **benign misattribution** — `seeded_fpr_defender` in `EVAL_180K.csv`
— because the wrapper rewrites only marked conversations, so the FPR is unchanged
from the benign setting. The scoring helpers (`code/score/eval_benign_v2_fpr.py`,
`eval_lmsys_fpr.py`) are vendored for the tier-(b) scoring step.
