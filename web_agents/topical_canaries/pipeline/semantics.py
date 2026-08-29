"""Label order for the pipeline scripts.

These scripts were written against ``load_semantics()``, which read the 28 keys
of ``semantic_canaries_topical.json``. That codebook is still what the generator
plants and the judge labels against, so it ships with the section -- but the
authoritative ORDER is ``../labels.py``, which recovers it from the checkpoint's
own sweep and metrics files and asserts it at import. Routing every caller
through one definition is what stops an edit to the codebook from silently
desynchronising the trainer's head order from the scorer's, which would produce
plausible and entirely wrong per-semantic numbers rather than an error.

TWO SOURCES, ONE ORDER
----------------------
``labels.py`` calls ``check_order()`` at import, which reads files that ship
*with the checkpoint*. That is the right behaviour for the scoring side, but it
would make the model-free stages of this pipeline -- corpus download, dataset
generation, judge labelling -- require a 2.9 GB checkpoint they never touch.

So: prefer ``labels.py``, and fall back to the codebook when no checkpoint is
present. The guarantee is preserved rather than weakened, because the two are
checked against each other whenever both are available:

    checkpoint present  ->  labels.py (already verified against the checkpoint),
                            and check_codebook() asserts the codebook matches it
    checkpoint absent   ->  codebook alone, for stages that cannot use a model
                            anyway; the order is re-verified as soon as any
                            stage that needs the checkpoint runs

``SOURCE`` records which path was taken so a caller can report it.
"""
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CODEBOOK = _HERE.parent / "semantic_canaries_topical.json"

sys.path.insert(0, str(_HERE.parent))

try:
    from labels import LABELS, MODEL_NAME  # noqa: E402  (asserts order vs checkpoint)

    SOURCE = "labels.py"
except (FileNotFoundError, SystemExit):
    # No checkpoint on this machine. Model-free stages still need the label set.
    LABELS = list(json.loads(_CODEBOOK.read_text()))
    MODEL_NAME = "answerdotai/ModernBERT-base"
    SOURCE = "codebook"


def check_codebook(path: Path = _CODEBOOK) -> None:
    """Assert the shipped codebook's key order matches ../labels.py exactly.

    A no-op when the codebook is missing, or when it was itself the source --
    comparing it against itself proves nothing.
    """
    if SOURCE != "labels.py" or not path.exists():
        return
    keys = list(json.loads(path.read_text()))
    if keys != list(LABELS):
        i = next(
            (i for i, (a, b) in enumerate(zip(keys, LABELS)) if a != b),
            min(len(keys), len(LABELS)),
        )
        raise RuntimeError(
            f"label order mismatch: {path.name} has {len(keys)} keys, labels.py "
            f"has {len(LABELS)}; first divergence at index {i}"
        )


def load_semantics(path: Path = _CODEBOOK) -> list[str]:
    """The 28 label names, in checkpoint head order."""
    return list(LABELS)


check_codebook()
