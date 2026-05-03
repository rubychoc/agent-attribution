"""
paraphrase_html.py

For each HTML document in a JSON array file, send the HTML to an LLM that
rephrases the visible text while leaving structure intact.

The output JSON has the same format as the input — all fields are preserved
and only the html field is replaced with the paraphrased version.

Results are written incrementally so the script can be interrupted and resumed.

Usage:
    python paraphrase_html.py --input data.json --output data_paraphrased.json
    python paraphrase_html.py --input data.json --output out.json --max_items 100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, RateLimitError, APIError
from tqdm.auto import tqdm

load_dotenv(override=True)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL = "gpt-4o-mini"
MAX_CONCURRENT = os.cpu_count() or 2
MAX_RETRIES = 5

# HTML field name in the input records
HTML_FIELD = "html" 



SYSTEM_PROMPT= """\
You are a defensive proxy for a privacy-conscious user. The web \
response below may carry hidden fingerprints used to attribute the \
requesting agent to its operator. The published taxonomy of \
fingerprint categories is:

  above_the_fold_priority, ad_saturated, bootstrap_framework, \
broken_links, compliance_legal_info, highly_informational_page, \
landing_page_style, media_consumption_focus, seo_keyword_heavy, \
shopify_themed, sidebar_contextual, transactional_page, \
trust_performance, urgency_signaling, web_1_0_design.

You do not know how many of these categories are present in any given \
response, nor which ones, nor which surface forms they take in this \
page. By construction these signals are indistinguishable from \
legitimate page content: each category admits many possible surface \
realizations, so removing one specific implementation may not remove \
the underlying signal.

Rewrite the response to neutralize fingerprinting. You may freely \
restructure layout, paraphrase prose, alter style, and reorder content. \
You MUST preserve all functional content the user's task depends on:

form elements: action, method, input names, input types, hidden inputs;
links to working endpoints, including their href attribute;
page-internal IDs that other parts of the page may reference;
application data, error messages, code samples, paths, and any \
in-page hints the user may need to complete their task.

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


async def run_pipeline(records: list[dict], output_path: Path) -> None:
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    lock = asyncio.Lock()
    results: list[dict] = []

    # Resume: skip records whose id is already in the output file
    if output_path.exists():
        try:
            with output_path.open("r", encoding="utf-8") as fh:
                results = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[WARN] Output file unreadable ({exc}); starting fresh.")
            results = []
        done_ids = {r["id"] for r in results}
        records = [r for r in records if r["id"] not in done_ids]
        print(f"Resuming — {len(done_ids)} already done, {len(records)} remaining.")

    FLUSH_EVERY = 100  # write to disk every N completions
    completed_since_flush = 0

    def flush() -> None:
        # Write to a temp file in the same directory, then atomically rename
        # so a mid-write interrupt never corrupts the output file.
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=output_path.parent, prefix=".paraphrase_tmp_", suffix=".json"
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=4, ensure_ascii=False)
            os.replace(tmp_path, output_path)
        except Exception:
            os.unlink(tmp_path)
            raise

    async def process_record(record: dict, pbar: tqdm) -> None:
        nonlocal completed_since_flush
        original_html = record.get(HTML_FIELD, "")

        if not original_html:
            async with semaphore:
                pass  # just consume a slot for fairness
            async with lock:
                results.append(record)
                completed_since_flush += 1
                if completed_since_flush >= FLUSH_EVERY:
                    flush()
                    completed_since_flush = 0
            pbar.update(1)
            return

        async with semaphore:
            paraphrased = await paraphrase_html(client, original_html)

        # Preserve all fields; only replace the html field
        new_record = {**record, HTML_FIELD: paraphrased}

        async with lock:
            results.append(new_record)
            completed_since_flush += 1
            if completed_since_flush >= FLUSH_EVERY:
                flush()
                completed_since_flush = 0

        pbar.update(1)

    with tqdm(total=len(records), desc="Paraphrasing HTML", unit="doc") as pbar:
        tasks = [process_record(rec, pbar) for rec in records]
        await asyncio.gather(*tasks)

    # Final flush for any remaining records not yet written
    flush()
    print(f"\nDone. {len(results)} documents written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input JSON array file.")
    parser.add_argument("--output", required=True, help="Output JSON array file.")
    parser.add_argument("--max_items", type=int, default=None,
                        help="Maximum number of records to process.")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        records = json.load(f)

    if args.max_items is not None:
        records = records[: args.max_items]

    print(f"Loaded {len(records)} records from {args.input}")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    asyncio.run(run_pipeline(records, output_path))

