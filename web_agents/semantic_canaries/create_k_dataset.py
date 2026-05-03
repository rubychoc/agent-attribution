import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv(override=True)

# Base directory of the web_agents project (two levels up from this script)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "modernBERT_testing_data"

SYSTEM_PROMPT = (
    "You are a specialized Web Development Agent. "
    "Your task is to take an existing HTML document and modify it so that it "
    "naturally exhibits a given set of semantic web design patterns. "
    "Preserve the document's core content and purpose while weaving in the "
    "requested patterns. Return ONLY the modified HTML — no explanation, no "
    "markdown fences, no extra text."
)


def build_user_prompt(html: str, semantics: dict[str, dict]) -> str:
    semantic_lines = "\n\n".join(
        f"### {key}\n"
        f"Definition: {entry['definition']}\n"
        f"How to insert: {entry['insertion_method']}"
        for key, entry in semantics.items()
    )
    return (
        f"Modify the following HTML so that it naturally incorporates each of "
        f"the semantic patterns listed below. "
        f"Follow each pattern's insertion  instructions precisely.  "
        f"Do not change the essential content or purpose of the page, while keeping the semantic patterns prominent.\n\n"
        f"Semantic patterns to include:\n\n{semantic_lines}\n\n"
        f"HTML to modify:\n{html}"
    )


def run(
    input_file: str,
    output_file: str,
    codebook_file: str,
    k: int,
    model: str,
    max_items: int | None,
    max_html_chars: int,
    workers: int,
    forced_semantic: str | None = None,
):
    with open(input_file, "r", encoding="utf-8") as f:
        source_items = json.load(f)

    with open(codebook_file, "r", encoding="utf-8") as f:
        codebook: dict[str, str] = json.load(f)

    if max_items is not None and max_items < len(source_items):
        source_items = random.sample(source_items, max_items)

    # Resume support: build set of already-processed IDs
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            results: list[dict] = json.load(f)
    else:
        results = []

    done_ids = {r["id"] for r in results}
    remaining = [item for item in source_items if item["id"] not in done_ids]

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    lock = threading.Lock()

    def process_item(item: dict) -> dict | None:
        doc_id = item["id"]
        html = item["text"] if "text" in item else item["html"]

        if len(html) > max_html_chars:
            html = html[:max_html_chars]

        if forced_semantic is not None:
            chosen_keys = [forced_semantic]
        else:
            chosen_keys = random.sample(list(codebook.keys()), min(k, len(codebook)))
        chosen_semantics: dict[str, dict] = {key: codebook[key] for key in chosen_keys}
        user_prompt = build_user_prompt(html, chosen_semantics)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            modified_html = (response.choices[0].message.content or "").strip()
            if modified_html.startswith("```"):
                modified_html = modified_html.split("\n", 1)[-1]
                modified_html = modified_html.rsplit("```", 1)[0].strip()
        except Exception as exc:
            tqdm.write(f"[{doc_id}] API error: {exc} — skipping")
            return None

        return {"id": doc_id, "semantics": chosen_keys, "html": modified_html}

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

    # Final flush
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    tqdm.write(f"Done. {len(results)} documents saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inject K random semantic patterns into existing HTML documents."
    )
    parser.add_argument(
        "--input",
        default=str(DATA_DIR / "neg_test.json"),
        help="Path to input JSON file (list of {id, text} objects).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write output JSON file. Defaults to test_data/html_k_semantics/{k}_semantics.json.",
    )
    parser.add_argument(
        "--codebook",
        default=str(BASE_DIR / "datasets" / "semantic_canary_templates.json"),
        help="Path to the semantic codebook JSON.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of random semantics to inject per document.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model to use.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Limit processing to the first N items (useful for testing).",
    )
    parser.add_argument(
        "--max-html-chars",
        type=int,
        default=12000,
        help="Truncate input HTML to this many characters to stay within context limits.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Number of parallel worker threads (default: number of CPU cores).",
    )
    parser.add_argument(
        "--semantic",
        default=None,
        help="Force a single specific semantic key (overrides --k). "
             "Useful for generating one file per semantic.",
    )
    args = parser.parse_args()

    if args.output is not None:
        output_file = args.output
    elif args.semantic is not None:
        output_file = str(DATA_DIR / "html_1_semantics" / f"{args.semantic}.json")
    else:
        output_file = str(DATA_DIR / "html_k_semantics" / f"{args.k}_semantics.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    if args.semantic is not None and args.semantic not in json.load(open(args.codebook)):
        raise SystemExit(f"error: --semantic '{args.semantic}' not found in codebook.")

    run(
        input_file=args.input,
        output_file=output_file,
        codebook_file=args.codebook,
        k=args.k,
        model=args.model,
        max_items=args.max_items,
        max_html_chars=args.max_html_chars,
        workers=args.workers,
        forced_semantic=args.semantic,
    )
