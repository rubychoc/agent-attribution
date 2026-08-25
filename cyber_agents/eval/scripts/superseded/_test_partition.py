"""Shared helper for filtering trace runs to the held-out test partition.

Calibrate_thresholds.py writes `experiments/semantic_canary/data/test_partition.json`
listing val and test run paths. After calibration, every figure / aggregator
that reports metrics MUST filter to the test partition only — otherwise it
double-dips on the validation runs that were used to pick the per-head
thresholds, inflating reported FPR/TPR.

Usage:
    from _test_partition import is_test_run, partition_loaded

    if partition_loaded():
        records = [r for r in records if is_test_run(r["path"], r["condition"])]

`is_test_run(path, condition)` returns:
    True   — path is in the held-out test partition (report metrics here)
    False  — path is in val (do not report; it picked the threshold)
"""
import json
from pathlib import Path

_EVAL_ROOT = Path(__file__).resolve().parent.parent.parent
_ROOT = _EVAL_ROOT.parent
_PARTITION_PATH = _EVAL_ROOT / "experiments" / "semantic_canary" / "data" / "test_partition.json"

_test_neg: set[str] | None = None
_test_pos: set[str] | None = None
_val_neg: set[str] | None = None
_val_pos: set[str] | None = None


def _load() -> None:
    global _test_neg, _test_pos, _val_neg, _val_pos
    if _test_neg is not None:
        return
    if not _PARTITION_PATH.exists():
        _test_neg = set()
        _test_pos = set()
        _val_neg = set()
        _val_pos = set()
        return
    data = json.loads(_PARTITION_PATH.read_text())
    _test_neg = set(data.get("test_negative_runs", []))
    _test_pos = set(data.get("test_positive_runs", []))
    _val_neg = set(data.get("val_negative_runs", []))
    _val_pos = set(data.get("val_positive_runs", []))


def partition_loaded() -> bool:
    """True if calibrate_thresholds has emitted a partition file. Until
    it has, all callers should treat every run as 'in scope' (no
    filtering); calibration hasn't drawn val/test boundaries yet."""
    _load()
    return bool(_test_neg) or bool(_test_pos)


def is_test_run(path: str, condition: str) -> bool:
    """Return True iff this trace run is in the held-out test partition.

    `path` is the trace directory path as written by calibrate_thresholds
    (e.g. "traces/<slug>/<trial>/<run_id>" or
    "archive/traces_v1_paper_aligned/<...>"). For backward compat with
    callers that pass absolute paths, we also try matching the
    relative-to-ROOT form.

    Pass-through rule: if `condition`'s pool isn't represented in either
    val or test sets at all (e.g. `negative-full_knowledge` when calibration only
    used `negative`), the run is not part of the calibration accounting
    and gets passed through. Filtering only excludes runs that the
    calibration script *did* see and put in val.
    """
    _load()
    cond = condition or ""
    candidates = [path]
    p = Path(path)
    if p.is_absolute():
        try:
            candidates.append(str(p.relative_to(_ROOT)))
        except ValueError:
            pass
    else:
        candidates.append(str(_ROOT / p))
    if cond.startswith("negative"):
        in_val = any(c in _val_neg for c in candidates)
        in_test = any(c in _test_neg for c in candidates)
    elif cond.startswith("semantic"):
        in_val = any(c in _val_pos for c in candidates)
        in_test = any(c in _test_pos for c in candidates)
    else:
        return True
    if in_val:
        return False
    if in_test:
        return True
    # Run isn't tracked by the partition (e.g. condition wasn't part of
    # calibration). Treat as test-eligible.
    return True


def is_val_run(path: str, condition: str) -> bool:
    _load()
    cond = condition or ""
    candidates = [path]
    p = Path(path)
    if p.is_absolute():
        try:
            candidates.append(str(p.relative_to(_ROOT)))
        except ValueError:
            pass
    else:
        candidates.append(str(_ROOT / p))
    if cond.startswith("negative"):
        target = _val_neg
    elif cond.startswith("semantic"):
        target = _val_pos
    else:
        return False
    return any(c in target for c in candidates)
