# Vendored from GAVEL

This directory vendors a small subset of the [GAVEL framework](https://arxiv.org/abs/2509.09245) (Rozenfeld et al., ICLR 2026). Only the pieces our pipeline imports are included; the full framework lives in the upstream repository.

## What is included

| File | Source | Used by |
|---|---|---|
| `models/rnn.py` | `gavel/models/rnn.py` | `pipeline/train_probes.py`, `pipeline/evaluate.py` (imports `TopicRNN`, `train_rnn_model`) |
| `training/utils.py` | `gavel/training/utils.py` | `pipeline/train_probes.py` (imports `WindowedSequenceDataset`) |

The empty `__init__.py` files are import shims so `gavel.models.rnn` and `gavel.training.utils` resolve correctly when `communication_agents/` is on the Python path.

## License

Apache License 2.0. See `LICENSE` in this directory. Copyright belongs to the upstream authors.

## Why vendor instead of `pip install`

GAVEL is a research framework, not a packaged dependency. Pinning to a specific upstream commit and shipping only the two files we use keeps the reviewer setup short (`pip install` of standard libraries, no submodule init) and makes the dependency surface explicit.
