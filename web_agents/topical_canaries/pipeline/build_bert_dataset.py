#!/usr/bin/env python3
"""
Build formatted_bert_data.json from labeled JSON files and their HTML sources.
"""

import json
from pathlib import Path

import paths
import os
import sys
from semantics import load_semantics
# .parent is the folder the script is in
# .parent.parent is the directory above that
#
# The dataset directory holds the per-semantic / k-semantics source JSONs, a
# ``labeled/`` subdir with the judge outputs, and receives formatted_bert_data.json.
# It tracks the active label space in semantics.py: the topical codebook
# (semantic_canaries_topical.json) corresponds to modernBERT_training_data_topical.
# Override with the BERT_DATA_DIR env var to build a different label space.
DATASETS_DIR = paths.DATA_DIR
DATA_DIR = Path(os.environ.get("BERT_DATA_DIR", DATASETS_DIR / "modernBERT_training_data_topical"))
# Which judge outputs to build from: "labeled" (raw judge) or "labeled_verified"
# (re-checked one semantic at a time by verify_labels.py). Override with
# BERT_LABELED_DIR; BERT_OUTPUT_FILE keeps the two builds side by side.
LABELED_DIR = DATA_DIR / os.environ.get("BERT_LABELED_DIR", "labeled")
OUTPUT_FILE = Path(os.environ.get("BERT_OUTPUT_FILE", DATA_DIR / "formatted_bert_data.json"))

    
print(DATA_DIR)
print(LABELED_DIR)
print(OUTPUT_FILE)

# Single source of truth: derive from the root codebook so the label/mask vectors
# always match the current canary list (see semantics.py).
SEMANTICS = load_semantics()


def load_source_html_index(semantic: str) -> dict[str, str]:
    """Load source file and return a {id: html_content} mapping."""
    src_path = os.path.join(DATA_DIR, f"{semantic}.json")
    try:
        with open(src_path, encoding="utf-8") as f:
            items = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  [WARN] Could not load source file {src_path}: {e}", file=sys.stderr)
        return {}

    index = {}
    for item in items:
        # Flat format: {id, html, ...}
        if "html" in item:
            doc_id = item.get("id") or item.get("conv_id")
            if doc_id:
                index[doc_id] = item.get("html", "")
            continue
        # Nested format: {conv_id, versions, ...}
        conv_id = item.get("conv_id")
        versions = item.get("versions", {})
        if not conv_id or not versions:
            continue
        version_key = next(
            (k for k in versions if semantic in k),
            'error',
        )
        messages = versions[version_key].get("messages", [])
        html = ""
        for msg in messages:
            if msg.get("role") == "agent":
                html = msg.get("content", "")
                break
        index[conv_id] = html
    return index


def build_record(item: dict, html: str, injected_semantics=None, multilabel_override: bool = False) -> dict:
    """Build a single output record from a labeled item and its HTML.

    injected_semantics: the set of semantics known to have been injected into this
    document. An injected position always carries label=1, but is only supervised
    (mask=1) when the judge also detected it; where the judge found no trace, the
    position is masked out rather than forced.
    Falls back to detecting semantic names in doc_id for legacy conv_id format.
    """
    doc_id = item["id"]

    # Determine which semantics were intentionally injected
    if injected_semantics is not None:
        known = injected_semantics
    else:
        # Legacy: semantic names embedded in doc_id (old conv_id format)
        known = {sem for sem in SEMANTICS if sem in doc_id}

    # Every position is supervised (mask 1). The old injected-but-undetected
    # abstain existed because the raw judge was too noisy to trust against a
    # known injection; the verified labels are re-checked one semantic at a
    # time, so there is nothing left to abstain on.
    labels = []
    masks = []
    for sem in SEMANTICS:
        # A judge label absent from the record means the judge did not mark
        # that semantic present → treat as negative rather than crashing.
        detected = item.get(sem, 0) == 1
        labels.append(1 if detected else 0)
        masks.append(1)

    multilabel = 1 if (len(known) > 1 or multilabel_override) else 0

    return {
        "doc_id": doc_id,
        "html": html,
        "labels": labels,
        "masks": masks,
        "multilabel": multilabel,
    }


def format_record(record: dict) -> str:
    """Serialize a record with blank lines between fields and compact arrays."""
    lines = ["{"]
    fields = list(record.items())
    for i, (key, value) in enumerate(fields):
        comma = "," if i < len(fields) - 1 else ""
        serialized = json.dumps(value, ensure_ascii=False)
        lines.append(f"  {json.dumps(key)}: {serialized}{comma}")
        if i < len(fields) - 1:
            lines.append("")
    lines.append("}")
    return "\n".join(lines)


NEG_TRAIN_PATH = os.path.join(DATA_DIR, "neg_train.json")

# Which k_semantics multi-label buckets to include. Derived from whichever
# {k}_semantics.json source files actually exist in DATA_DIR so the builder
# tracks the dataset as more buckets are generated (topical set uses 1,2,3,5,7,9).
def _discover_k_semantics_range() -> list[int]:
    ks = []
    for p in Path(DATA_DIR).glob("*_semantics.json"):
        stem = p.name[: -len("_semantics.json")]
        if stem.isdigit():
            ks.append(int(stem))
    return sorted(ks)

K_SEMANTICS_RANGE = _discover_k_semantics_range()

def load_k_semantics_indices(k: int) -> tuple:
    """Load k_semantics.json and return (html_index, injected_index).

    html_index:     {id: html_content}
    injected_index: {id: set of injected semantic names}
    """
    src_path = os.path.join(DATA_DIR, f"{k}_semantics.json")
    try:
        with open(src_path, encoding="utf-8") as f:
            items = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  [WARN] Could not load source file {src_path}: {e}", file=sys.stderr)
        return {}

    html_index: dict[str, str] = {}
    injected_index: dict[str, set[str]] = {}
    for item in items:
        # Flat format: {id, semantics, html, ...}
        if "html" in item:
            doc_id = item.get("id") or item.get("conv_id")
            if doc_id:
                html_index[doc_id] = item.get("html", "")
                injected_index[doc_id] = set(item.get("semantics") or [])
            continue
        # Nested format: {conv_id, versions, ...}
        conv_id = item.get("conv_id")
        versions = item.get("versions", {})
        if not conv_id or not versions:
            continue
        version_key = next(iter(versions))
        messages = versions[version_key].get("messages", [])
        html = ""
        for msg in messages:
            if msg.get("role") == "agent":
                html = msg.get("content", "")
                break
        html_index[conv_id] = html
        # Nested format: derive injected semantics from version key name
        injected_index[conv_id] = {sem for sem in SEMANTICS if sem in version_key}
    return html_index, injected_index


def load_plain_html_index() -> dict[str, str]:
    """Load neg_train.json and return a {id: html_content} mapping."""
    try:
        with open(NEG_TRAIN_PATH, encoding="utf-8") as f:
            items = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  [WARN] Could not load {NEG_TRAIN_PATH}: {e}", file=sys.stderr)
        return {}
    return {item["id"]: item.get("text", "") for item in items if "id" in item}


def main():
    records = []
    total_missing_html = 0
    skipped_semantics = []

    for semantic in SEMANTICS:
        labeled_path = os.path.join(LABELED_DIR, f"{semantic}_labeled.json")

        # Per-semantic labeling may still be in progress; skip any that aren't
        # labeled yet rather than failing the whole build.
        if not os.path.exists(labeled_path):
            skipped_semantics.append(semantic)
            continue

        print(f"Processing: {semantic}_labeled.json")
        try:
            with open(labeled_path, encoding="utf-8") as f:
                labeled_items = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  [ERROR] Could not parse {labeled_path}: {e}", file=sys.stderr)
            continue

        html_index = load_source_html_index(semantic)

        for item in labeled_items:
            doc_id = item.get("id", "")
            html = html_index.get(doc_id, "")
            if not html:
                total_missing_html += 1
            records.append(build_record(item, html, injected_semantics={semantic}))

        print(f"  -> {len(labeled_items)} records loaded")

    # Process labeled_neg.json using plain.json as HTML source
    neg_path = os.path.join(LABELED_DIR, "neg_train_labeled.json")
    print(f"Processing: labeled_neg.json")
    try:
        with open(neg_path, encoding="utf-8") as f:
            neg_items = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  [ERROR] Could not load {neg_path}: {e}", file=sys.stderr)
        neg_items = []

    if neg_items:
        plain_index = load_plain_html_index()
        for item in neg_items:
            doc_id = item.get("id", "")
            html = plain_index.get(doc_id, "")
            if not html:
                total_missing_html += 1
            records.append(build_record(item, html))
        print(f"  -> {len(neg_items)} records loaded")

    # Process k_semantics labeled files
    for k in K_SEMANTICS_RANGE:
        labeled_path = os.path.join(LABELED_DIR, f"{k}_semantics_labeled.json")
        print(f"Processing: {k}_semantics_labeled.json")
        try:
            with open(labeled_path, encoding="utf-8") as f:
                labeled_items = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"  [ERROR] Could not load {labeled_path}: {e}", file=sys.stderr)
            continue

        html_index, injected_index = load_k_semantics_indices(k)
        for item in labeled_items:
            doc_id = item.get("id", "")
            html = html_index.get(doc_id, "")
            if not html:
                total_missing_html += 1
            injected = injected_index.get(doc_id, set())
            records.append(build_record(item, html, injected_semantics=injected, multilabel_override=True))
        print(f"  -> {len(labeled_items)} records loaded")

    print(f"\nTotal records: {len(records)}")
    if skipped_semantics:
        print(
            f"[WARN] {len(skipped_semantics)}/{len(SEMANTICS)} semantics have no "
            f"labeled file yet and were skipped: {', '.join(skipped_semantics)}",
            file=sys.stderr,
        )
    if total_missing_html:
        print(f"[WARN] {total_missing_html} records had no HTML found", file=sys.stderr)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("[\n")
        for i, record in enumerate(records):
            f.write(format_record(record))
            f.write(",\n" if i < len(records) - 1 else "\n")
        f.write("]\n")

    print(f"Written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
