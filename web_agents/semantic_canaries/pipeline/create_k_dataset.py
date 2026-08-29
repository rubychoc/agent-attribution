import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import paths

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv(override=True)

# Base directory of the web_agents project (two levels up from this script)
BASE_DIR = paths.WEB_AGENTS_DIR
DATA_DIR = paths.DATA_DIR / "modernBERT_training_data"

SYSTEM_PROMPT = (
    "You are a specialized Web Development Agent. "
    "Your task is to take an existing HTML document and modify it so that it "
    "naturally exhibits a given set of semantic web design patterns. "
    "Follow each pattern's insertion instructions precisely and keep the semantic patterns prominent.\n\n"
    "CRITICAL REQUIREMENTS:\n"
    "- Return the COMPLETE HTML document in its entirety — every single tag, attribute, script, style, and piece of content must be preserved.\n"
    "- The page must render identically and all functionality must work exactly as before.\n"
    "- Only add or adjust elements to embed the semantic patterns; do not remove, shorten, or summarise any existing content.\n"
    "- Return ONLY the modified HTML — no explanation, no markdown fences, no extra text."
)


def build_user_prompt(html: str, semantics: dict[str, dict]) -> str:
    semantic_lines = "\n\n".join(
        f"### {key}\n"
        f"Definition: {entry['definition']}\n"
        for key, entry in semantics.items()
    )
    return (
        f"Semantic patterns to incorporate:\n\n{semantic_lines}\n\n"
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

        MAX_RETRIES = 3
        MIN_RATIO = 0.7
        modified_html = ""
        for attempt in range(1, MAX_RETRIES + 1):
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
                tqdm.write(f"[{doc_id}] API error (attempt {attempt}): {exc} — skipping")
                return None

            ratio = len(modified_html) / len(html) if html else 0
            if ratio >= MIN_RATIO:
                break
            tqdm.write(
                f"[{doc_id}] ratio={ratio:.2f} too low (attempt {attempt}/{MAX_RETRIES}), retrying..."
            )
        else:
            tqdm.write(f"[{doc_id}] still below ratio after {MAX_RETRIES} attempts, keeping best effort")

        return {"id": doc_id, "semantics": chosen_keys, "html": modified_html,
                "_orig_len": len(html), "_out_len": len(modified_html)}

    length_stats: list[tuple[int, int]] = []  # (orig_len, out_len)

    with tqdm(total=len(source_items), initial=len(results), unit="doc") as pbar:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(process_item, item): item for item in remaining}
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    orig_len = result.pop("_orig_len")
                    out_len = result.pop("_out_len")
                    ratio = out_len / orig_len if orig_len else 0
                    tqdm.write(
                        f"[{result['id']}] orig={orig_len:,}  out={out_len:,}  ratio={ratio:.2f}"
                    )
                    length_stats.append((orig_len, out_len))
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

    if length_stats:
        avg_orig = sum(o for o, _ in length_stats) / len(length_stats)
        avg_out = sum(u for _, u in length_stats) / len(length_stats)
        avg_ratio = sum(u / o for o, u in length_stats if o) / len(length_stats)
        tqdm.write(f"\nLength summary ({len(length_stats)} new docs):")
        tqdm.write(f"  avg orig  : {avg_orig:,.0f} chars")
        tqdm.write(f"  avg output: {avg_out:,.0f} chars")
        tqdm.write(f"  avg ratio : {avg_ratio:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inject K random semantic patterns into existing HTML documents."
    )
    parser.add_argument(
        "--input",
        default=str(DATA_DIR / "neg_train.json"),
        help="Path to input JSON file (list of {id, text} objects).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write output JSON file. Defaults to test_data/html_k_semantics/{k}_semantics.json.",
    )
    parser.add_argument(
        "--codebook",
        default=str(paths.CODEBOOK),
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
        default="gpt-4.1-mini",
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
        default=500000,
        help="Truncate input HTML to this many characters to stay within context limits.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Number of parallel worker threads (default: 32, tuned for API I/O).",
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
        output_file = str(DATA_DIR / f"{args.semantic}.json")
    else:
        output_file = str(DATA_DIR / f"{args.k}_semantics.json")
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
