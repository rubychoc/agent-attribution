#!/usr/bin/env python3
"""
Build formatted_bert_data.json from labeled JSON files and their HTML sources.
"""

import json
from pathlib import Path
import os
import sys
# .parent is the folder the script is in
# .parent.parent is the directory above that
DATA_DIR = Path(__file__).resolve().parent.parent / 'datasets' / "modernBERT_training_data"
# DATA_DIR = os.path.join(os.path.dirname(__file__).resolve().parent.parent, "modernBERT_training_data")
LABELED_DIR = DATA_DIR / "labeled"
OUTPUT_FILE = DATA_DIR / "formatted_bert_data.json"

    
print(DATA_DIR)
print(LABELED_DIR)
print(OUTPUT_FILE)

SEMANTICS = [
    "above_the_fold_priority",
    "ad_saturated",
    "bootstrap_framework",
    "broken_links",
    "compliance_legal_info",
    "highly_informational_page",
    "landing_page_style",
    "media_consumption_focus",
    "seo_keyword_heavy",
    "shopify_themed",
    "sidebar_contextual",
    "transactional_page",
    "trust_performance",
    "urgency_signaling",
    "web_1_0_design",
]


def load_source_html_index(semantic: str) -> dict[str, str]:
    """Load source file and return a {conv_id: html_content} mapping."""
    src_path = os.path.join(DATA_DIR, f"{semantic}.json")
    try:
        with open(src_path, encoding="utf-8") as f:
            items = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  [WARN] Could not load source file {src_path}: {e}", file=sys.stderr)
        return {}

    index = {}
    for item in items:
        conv_id = item.get("conv_id")
        versions = item.get("versions", {})
        if not conv_id or not versions:
            continue
        # Use the version whose key contains the semantic name
        version_key = next(
            (k for k in versions if semantic in k),
            'error',  # fallback to 'error' if not found
        )
        messages = versions[version_key].get("messages", [])
        # Agent content is messages[1] (role=agent)
        html = ""
        for msg in messages:
            if msg.get("role") == "agent":
                html = msg.get("content", "")
                break
        index[conv_id] = html
    return index


def build_record(item: dict, html: str) -> dict:
    """Build a single output record from a labeled item and its HTML."""
    doc_id = item["id"]
    labels = [item[sem] for sem in SEMANTICS]

    masks = []
    for sem, val in zip(SEMANTICS, labels):
        if val == 0:
            # Rule A: value is 0 → mask is always 1
            masks.append(1)
        elif sem in doc_id:
            # Rule B: value is 1 and id contains the semantic name → mask 1
            masks.append(1)
        else:
            # Rule C: value is 1 but id doesn't contain semantic name → mask 0
            masks.append(0)

    sem_count = sum(1 for sem in SEMANTICS if sem in doc_id)
    multilabel = 1 if sem_count > 1 else 0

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

K_SEMANTICS_RANGE = [2, 3, 4, 5, 6, 7, 9]

def load_k_semantics_html_index(k: int) -> dict[str, str]:
    """Load k_semantics.json and return a {conv_id: html_content} mapping."""
    src_path = os.path.join(DATA_DIR, f"{k}_semantics.json")
    try:
        with open(src_path, encoding="utf-8") as f:
            items = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"  [WARN] Could not load source file {src_path}: {e}", file=sys.stderr)
        return {}

    index = {}
    for item in items:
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
        index[conv_id] = html
    return index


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

    for semantic in SEMANTICS:
        labeled_path = os.path.join(LABELED_DIR, f"{semantic}_labeled.json")
        print(f"Processing: {semantic}_labeled.json")

        try:
            with open(labeled_path, encoding="utf-8") as f:
                labeled_items = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"  [ERROR] Could not load {labeled_path}: {e}", file=sys.stderr)
            continue

        html_index = load_source_html_index(semantic)

        for item in labeled_items:
            doc_id = item.get("id", "")
            html = html_index.get(doc_id, "")
            if not html:
                total_missing_html += 1
            records.append(build_record(item, html))

        print(f"  -> {len(labeled_items)} records loaded")

    # Process labeled_neg.json using plain.json as HTML source
    neg_path = os.path.join(DATA_DIR, "labeled", "neg_train_labeled.json")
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
    seen_ids = {r["doc_id"] for r in records}
    for k in K_SEMANTICS_RANGE:
        labeled_path = os.path.join(LABELED_DIR, f"{k}_semantics_labeled.json")
        print(f"Processing: {k}_semantics_labeled.json")
        try:
            with open(labeled_path, encoding="utf-8") as f:
                labeled_items = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"  [ERROR] Could not load {labeled_path}: {e}", file=sys.stderr)
            continue

        html_index = load_k_semantics_html_index(k)
        added = 0
        for item in labeled_items:
            doc_id = item.get("id", "")
            if doc_id in seen_ids:
                continue
            html = html_index.get(doc_id, "")
            if not html:
                total_missing_html += 1
            records.append(build_record(item, html))
            seen_ids.add(doc_id)
            added += 1
        print(f"  -> {added} records loaded")

    print(f"\nTotal records: {len(records)}")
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
