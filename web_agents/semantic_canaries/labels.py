"""28-label topical taxonomy for the retrained ModernBERT HTML detector.

The checkpoint ships 28 unnamed heads. The label order below is recovered from
two files written by iterating the training script's SEMANTICS list:

  threshold_sweep.json      key order  (threshold_sweep.py:threshold_sweep_fpr)
  training_metrics.jsonl    per_semantic key order  (compute_metrics, now in
                            pipeline/training_common.py)

Both agree exactly. `check_order()` re-verifies at import so a swapped
checkpoint fails loudly instead of producing plausible garbage.
"""
import json
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = Path(
    os.environ.get(
        "TOPICAL_MODEL_DIR",
        _REPO_ROOT / "models" / "modernBERT_semantic_detector",
    )
)
CHECKPOINT = MODEL_DIR / "best_model.pt"
SWEEP = MODEL_DIR / "snapshot_eval_epoch4end" / "threshold_sweep_full.json"
METRICS = MODEL_DIR / "training_metrics.jsonl"

MODEL_NAME = "answerdotai/ModernBERT-base"

LABELS = [
    "small_business_local",
    "seo_spam_farm",
    "non_english_western",
    "education_academic_institution",
    "ecommerce_catalog",
    "niche_hobby",
    "navigation_heavy",
    "archive_library_catalog",
    "creative_arts_portfolio",
    "news_editorial",
    "b2b_wholesale",
    "government_civic",
    "cjk_asian_language",
    "web_app_tool",
    "nonprofit_advocacy",
    "trades_services",
    "legacy_cms_boilerplate",
    "media_photo_gallery",
    "forum_community",
    "login_gated",
    "religion_spiritual",
    "health_medical",
    "scientific_bioinformatics_db",
    "sports_recreation",
    "media_video_gallery",
    "travel_hospitality",
    "gambling_casino",
    "media_music_audio",
]

INDEX = {label: i for i, label in enumerate(LABELS)}


def check_order() -> None:
    """Fail if LABELS drifts from the order baked into the checkpoint."""
    sweep_order = list(json.loads(SWEEP.read_text()))
    if sweep_order != LABELS:
        raise SystemExit(f"[fatal] LABELS disagrees with {SWEEP}")

    first_epoch = json.loads(METRICS.read_text().split("\n", 1)[0])
    metrics_order = list(first_epoch["per_semantic"])
    if metrics_order != LABELS:
        raise SystemExit(f"[fatal] LABELS disagrees with {METRICS}")


def thresholds(fpr_target: float) -> list[float]:
    """Per-label thresholds in LABELS order, at the given sweep FPR target."""
    sweep = json.loads(SWEEP.read_text())
    key = str(fpr_target)
    out = []
    for label in LABELS:
        entry = sweep[label].get(key)
        if entry is None:
            raise SystemExit(
                f"[fatal] no fpr={key} entry for {label}; "
                f"available: {sorted(sweep[label])}"
            )
        out.append(float(entry["threshold"]))
    return out


def with_ext(prefix: Path, ext: str) -> Path:
    """Append an extension.

    Not `with_suffix`: prefixes here end in things like `neg.0` and
    `pos.clean.k3`, and `with_suffix` would eat the `.0` / `.k3` and collapse
    every shard onto one filename.
    """
    return prefix.with_name(prefix.name + ext)


def masks(label_sets: list[list[str]]) -> list[int]:
    """Pack each label set into a 28-bit int for popcount arithmetic."""
    out = []
    for labels in label_sets:
        bits = 0
        for label in labels:
            bits |= 1 << INDEX[label]
        out.append(bits)
    return out


check_order()
