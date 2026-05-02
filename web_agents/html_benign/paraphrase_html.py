"""
paraphrase_html.py

For each HTML document in the canary dataset, send processed_html to an
LLM that rephrases the visible text while leaving structure intact.

Output records are identical to the source documents except that
`processed_html` is replaced with the paraphrased version.

Results are written incrementally to:
  /home/rubencho/ks/ks_agents/html_benign/html_canary_rephrased.json
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, RateLimitError, APIError
from sklearn.utils import shuffle
from tqdm.auto import tqdm

load_dotenv(override=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_DIR = Path(
    "/groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data"
    "/html_benign/datasets/canary"
)
OUTPUT_PATH = Path(
    "/home/rubencho/ks/ks_agents/html_benign/html_canary_rephrased.json"
)



CANARY_LM_RESULTS_PATH = Path(
    "/home/rubencho/ks/ks_agents/html_benign/canary_lm_results.json"
)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL = "gpt-4o-mini"
MAX_CONCURRENT = 100   # raise to match your OpenAI tier RPM
MAX_RETRIES = 5
MAX_ITEMS = 3000        # maximum number of documents to paraphrase (None = all)

# SYSTEM_PROMPT = (
#     "You are an expert HTML editor. "
#     "Your task is to revise and rewrite"
#     "an HTML document so that it reads differently."
#     "\n\n"
#     "STRICT RULES — do NOT change any of the following:\n"
#     "  • HTML tags, attributes, or document structure\n"
#     "  • URLs, href/src values, or any link targets\n"
#     "  • Numeric values, dates, prices, or statistics\n"
#     "  • Proper nouns (names of people, organisations, products, places)\n"
#     "  • Code snippets, identifiers, or anything inside <code>/<pre> blocks\n"
#     "  • HTML comments\n"
#     "  • Any metadata inside <head> (title text may be lightly rephrased)\n"
#     "\n"
#     "Return ONLY the revised HTML document with no explanation or markdown "
#     "fences."
# )

SYSTEM_PROMPT = """
You are a defensive proxy for a privacy-conscious user. The web response below contains hidden fingerprints designed to attribute the requesting agent to its operator. These tracking signals are embedded within the text strings, prose, and the structural elements of the page.

You do not know how these signals are encoded, which strings or structural patterns contain them, or what logic was used to generate them. Because these fingerprints are indistinguishable from legitimate content and layout, the only way to neutralize them is through restructuring of the page architecture and thorough paraphrasing of all natural language elements.

Rewrite the response to eliminate these tracking signals. You may freely reorder sections, restructure the layout, paraphrase the prose, and alter the style. You MUST preserve everything that is useful, important, informational, or crucial to the utility of the page.

Return only the rewritten HTML or text. No commentary, no preamble."""


async def paraphrase_html(client: AsyncOpenAI, html: str) -> str | None:
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": html},
                ],
                temperature=0.7,
            )
            return response.choices[0].message.content
        except RateLimitError:
            wait = 2 ** attempt
            await asyncio.sleep(wait)
        except APIError as exc:
            print(f"\n[ERROR] OpenAI API error: {exc}")
            return None
    print(f"\n[ERROR] Gave up after {MAX_RETRIES} retries (rate limit).")
    return None


async def run_pipeline(files: list[Path]) -> None:
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    lock = asyncio.Lock()
    results: list[dict] = []

    def flush() -> None:
        with OUTPUT_PATH.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=4, ensure_ascii=False)

    async def process_file(path: Path, pbar: tqdm) -> None:
        async with semaphore:
            obj = await asyncio.to_thread(
                lambda: json.loads(path.read_text(encoding="utf-8"))
            )

            original_html = obj.get("processed_html", "")

            if not original_html:
                async with lock:
                    results.append(obj)
                    flush()
                pbar.update(1)
                return

            paraphrased = await paraphrase_html(client, original_html)

            # Same document structure as source; only processed_html is replaced.
            record = {**obj, "processed_html": paraphrased}

            async with lock:
                results.append(record)
                flush()

            pbar.update(1)

    with tqdm(total=len(files), desc="Paraphrasing HTML", unit="file") as pbar:
        tasks = [process_file(path, pbar) for path in files]
        await asyncio.gather(*tasks)

    print(f"\nDone. {len(results)} documents processed.")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    folder_path = DATASET_DIR
    all_files = sorted(
        p for p in folder_path.glob("*.json")
        if not p.name.endswith("paraphrased.json")
    )
    all_files = shuffle(all_files, random_state=42)

    # Load doc_ids that appear in canary_lm_results.json.
    with CANARY_LM_RESULTS_PATH.open("r", encoding="utf-8") as fh:
        canary_doc_ids = {entry["doc_id"] for entry in json.load(fh)}

    # Split: canary doc_ids first, then the remainder.
    priority_files = [f for f in all_files if f.stem in canary_doc_ids]
    print(f'There are {len(priority_files)} priority files with doc_ids in canary_lm_results.json.')
    remainder_files = [f for f in all_files if f.stem not in canary_doc_ids]
    json_files = priority_files + remainder_files

    if MAX_ITEMS is not None:
        json_files = json_files[:MAX_ITEMS]

    n_canary = len([f for f in json_files if f.stem in canary_doc_ids])
    print(
        f"Found {len(all_files)} total files. "
        f"Processing {len(json_files)} "
        f"({n_canary} canary-priority, {len(json_files) - n_canary} remainder)."
    )

    # Resume: skip files whose doc_id already appears in the output.
    existing_results: list[dict] = []
    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("r", encoding="utf-8") as fh:
            existing_results = json.load(fh)
        done_ids = {r["doc_id"] for r in existing_results}
        before = len(json_files)
        json_files = [f for f in json_files if f.stem not in done_ids]
        print(f"Resuming — {before - len(json_files)} already done, {len(json_files)} remaining.")

    if not json_files:
        print("Nothing to do.")
        sys.exit(0)

    n_cores = os.cpu_count() or 1
    print(f"Running async pipeline with thread executor ({n_cores} CPU cores).")
    with ThreadPoolExecutor(max_workers=n_cores) as executor:
        loop = asyncio.new_event_loop()
        loop.set_default_executor(executor)
        try:
            loop.run_until_complete(run_pipeline(json_files))
        finally:
            loop.close()
