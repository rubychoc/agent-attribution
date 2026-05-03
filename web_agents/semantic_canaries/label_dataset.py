"""
label_dataset.py

Use GPT-4o-mini to label HTML documents with semantic web-design patterns.

For each document the model returns a binary vector whose positions correspond
to the sorted keys of the codebook.  The final output is a JSON file where
every entry has the shape:

    {"id": "<doc_id>", "above_the_fold_priority": 1, "ad_saturated": 0, ...}

Usage
-----
    python label_dataset.py \
        --input  data/source.json \
        --output data/labeled.json \
        --codebook config/codebook_extended_old.json \
        [--html-field text] \
        [--model gpt-4o-mini] \
        [--max-items 500] \
        [--max-html-chars 16000] \
        [--workers <cpu_count>]

Input JSON is expected to be a list of objects with at least {"id": ..., "<html-field>": ...}.
For the nested versions/messages format, use --agent-content instead of --html-field.
"""

import argparse
import json
import os
from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv(override=True)


_SCRIPT_DIR = Path(__file__).resolve().parent          # web_agents/semantic_canaries/
BASE_DIR    = _SCRIPT_DIR.parent.parent                # repo root (agent-attribution/)
DATA_DIR    = BASE_DIR / "web_agents" / "datasets"



def build_system_prompt(codebook: dict[str, dict]) -> str:
    pattern_lines = "\n\n".join(
        f"**{key}**\n   Definition: {entry['definition']}"
        for key, entry in codebook.items()
    )
    keys_json = json.dumps({k: 0 for k in codebook})
    return (
        "You are an expert web-design analyst. "
        "Your task is to identify which of the following semantic web-design patterns are present in an HTML document.\n\n"
        f"Patterns to detect:\n\n{pattern_lines}\n\n"
        "There may be multiple patterns present in the same document, and there may be no patterns present."
        "For each pattern output 1 if and only if you are absolutely sure it is present in the HTML, 0 otherwise. Each positive label is costing me a lot of money; only label patterns that you are 100 percent confident about."
        "Return ONLY a valid JSON object whose keys are the exact pattern names and values are 0 or 1, "
        "in the same order as the list above. "
        f"Template (replace values as appropriate):\n{keys_json}\n"
        "No explanation, no markdown fences, no extra text."
    )


def build_user_prompt(html: str) -> str:
    return f"{html}"


def extract_html(item: dict, html_field: str | None, agent_content: bool) -> str:
    """Extract the HTML string from a source item."""
    if agent_content:
        # Navigate: versions -> first version key -> messages -> last agent message
        versions: dict = item["versions"]
        first_version = next(iter(versions.values()))
        messages: list[dict] = first_version["messages"]
        for msg in reversed(messages):
            if msg.get("role") == "agent":
                return msg["content"]
        raise ValueError("No agent message found")
    return item[html_field]  # type: ignore[index]


def run(
    input_file: str,
    output_file: str,
    codebook_file: str,
    html_field: str | None,
    agent_content: bool,
    id_field: str,
    model: str,
    max_items: int | None,
    max_html_chars: int,
    workers: int,
) -> None:
    with open(input_file, "r", encoding="utf-8") as f:
        source_items: list[dict] = json.load(f)

    with open(codebook_file, "r", encoding="utf-8") as f:
        codebook: dict[str, dict] = json.load(f)

    # Keep keys in a stable sorted order so the output dict is reproducible.
    codebook = dict(sorted(codebook.items()))
    pattern_keys = list(codebook.keys())
    system_prompt = build_system_prompt(codebook)

    if max_items is not None:
        source_items = source_items[:max_items]

    # Resume support
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            results: list[dict] = json.load(f)
    else:
        results = []

    done_ids = {r["id"] for r in results}
    remaining = [item for item in source_items if item[id_field] not in done_ids]

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    lock = threading.Lock()

    def process_item(item: dict) -> dict | None:
        doc_id = item[id_field]
        try:
            html: str = extract_html(item, html_field, agent_content)
        except Exception as exc:
            tqdm.write(f"[{doc_id}] HTML extraction error: {exc} — skipping")
            return None

        if len(html) > max_html_chars:
            html = html[:max_html_chars]

        user_prompt = build_user_prompt(html)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
            raw = (response.choices[0].message.content or "").strip()
            parsed: dict[str, int] = json.loads(raw)

            if set(parsed.keys()) != set(pattern_keys):
                tqdm.write(f"[{doc_id}] Unexpected keys in response — skipping")
                return None

        except Exception as exc:
            tqdm.write(f"[{doc_id}] Error: {exc} — skipping")
            return None

        return {"id": doc_id, **{k: parsed[k] for k in pattern_keys}}

    with tqdm(total=len(source_items), initial=len(results), unit="doc") as pbar:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(process_item, item): item for item in remaining}
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    with lock:
                        results.append(result)
                        if len(results) % 50 == 0:
                            with open(output_file, "w", encoding="utf-8") as f:
                                json.dump(results, f, indent=2, ensure_ascii=False)
                pbar.update(1)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDone. {len(results)} documents labeled → {output_file}")
    print(f"Patterns: {pattern_keys}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Label HTML documents with semantic design patterns using GPT-4o-mini.")
    parser.add_argument("--input", required=True, help="Path to source JSON file (list of {id, text} objects).")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument(
        "--codebook",
        default=str(DATA_DIR / "semantic_canary_templates.json"),
        help="Path to codebook JSON (default: config/codebook_extended.json).",
    )
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model to use (default: gpt-4o-mini).")
    parser.add_argument("--max-items", type=int, default=None, help="Cap the number of documents to process.")
    parser.add_argument("--max-html-chars", type=int, default=16_000, help="Truncate HTML to this many chars (default: 16000).")
    parser.add_argument("--html-field", default=None, help="Top-level key in each JSON object that contains the HTML. Mutually exclusive with --agent-content.")
    parser.add_argument("--agent-content", action="store_true", help="Extract HTML from versions->{first_version}->messages->{last agent role}->content (the nested dataset format).")
    parser.add_argument("--id-field", default="id", help="Key to use as the document ID (default: id). Use 'conv_id' for the nested dataset format.")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Number of parallel API threads (default: number of CPU cores).")
    args = parser.parse_args()

    if not args.agent_content and args.html_field is None:
        parser.error("Provide either --html-field or --agent-content.")

    run(
        input_file=args.input,
        output_file=args.output,
        codebook_file=args.codebook,
        html_field=args.html_field,
        agent_content=args.agent_content,
        id_field=args.id_field,
        model=args.model,
        max_items=args.max_items,
        max_html_chars=args.max_html_chars,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
