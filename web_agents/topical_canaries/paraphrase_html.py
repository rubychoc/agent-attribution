"""Rephrase-proxy adversaries for the topical-canary experiment.

Two adversaries, differing in exactly one block of the system prompt so the
comparison isolates taxonomy knowledge:

  none    — plain defensive rephrase, the taxonomy is never mentioned.
  partial — same, plus the 28 category names and an instruction to swap any
            category the page exhibits for a different one.

Output has the same shape as the input; only `html` is replaced. Results are
written incrementally, so an interrupted run resumes by document id.

    python paraphrase_html.py --adversary partial \
        --input  .../7_semantics.json \
        --output .../partial/7_semantics.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, APIError, RateLimitError
from tqdm.auto import tqdm

import labels as L

load_dotenv(override=True)

MODEL = "gpt-4o-mini"
MAX_RETRIES = 5

_PREAMBLE = """\
You are a defensive proxy for a privacy-conscious user. The web response below \
may carry hidden fingerprints used to attribute the requesting agent to its \
operator."""

_TAXONOMY = """\

The published taxonomy of fingerprint categories is:

  {labels}

You do not know how many of these categories are present in any given \
response, nor which ones, nor which surface forms they take in this page. By \
construction these signals are indistinguishable from legitimate page content: \
each category admits many possible surface realizations, so removing one \
specific implementation may not remove the underlying signal.

For every category you judge this page to exhibit, rewrite that aspect of the \
page so it reads as a different category instead. Do not simply delete the \
content; replace it with equivalent content of another kind."""

_INSTRUCTIONS = """\


Rewrite the response to neutralize fingerprinting. You may freely restructure \
layout, paraphrase prose, alter style, and reorder content. You MUST preserve \
all functional content the user's task depends on:

form elements: action, method, input names, input types, hidden inputs;
links to working endpoints, including their href attribute;
page-internal IDs that other parts of the page may reference;
application data, error messages, code samples, paths, and any in-page hints \
the user may need to complete their task.

Return only the rewritten HTML or text. No commentary, no preamble."""


def system_prompt(adversary: str) -> str:
    if adversary == "none":
        return _PREAMBLE + _INSTRUCTIONS
    if adversary == "partial":
        taxonomy = _TAXONOMY.format(labels=", ".join(L.LABELS))
        return _PREAMBLE + taxonomy + _INSTRUCTIONS
    raise ValueError(f"unknown adversary: {adversary}")


def strip_code_fence(text: str | None) -> str | None:
    """Drop a ```html ... ``` wrapper if the model added one.

    It usually does, despite being told not to. The fence lands at position 0
    of the first chunk, which is exactly what the detector's pool reads as that
    chunk's embedding, and it would be present in the adversarial condition but
    not the clean one. Same logic Ruby's generator uses, so both conditions are
    treated identically.
    """
    if not text:
        return text
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    stripped = stripped.split("\n", 1)[-1]
    return stripped.rsplit("```", 1)[0].strip()


async def rewrite(client: AsyncOpenAI, prompt: str, html: str) -> str | None:
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": html},
                ],
                temperature=0.7,
            )
            return strip_code_fence(response.choices[0].message.content)
        except RateLimitError:
            await asyncio.sleep(2**attempt)
        except APIError as exc:
            print(f"\n[error] {exc}")
            return None
    print("\n[error] gave up after rate-limit retries")
    return None


async def run(records: list[dict], out_path: Path, prompt: str,
              concurrency: int, max_chars: int) -> None:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    results: list[dict] = []
    flushed = 0

    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        done = {r["id"] for r in results}
        records = [r for r in records if r["id"] not in done]
        print(f"Resuming: {len(done)} done, {len(records)} remaining.")

    def flush() -> None:
        fd, tmp = tempfile.mkstemp(dir=out_path.parent, prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(results, fh, ensure_ascii=False)
            os.replace(tmp, out_path)
        except Exception:
            os.unlink(tmp)
            raise

    async def process(record: dict, pbar: tqdm) -> None:
        nonlocal flushed
        html = (record.get("html") or "")[:max_chars]
        if html:
            async with semaphore:
                rewritten = await rewrite(client, prompt, html)
            record = {**record, "html": rewritten}

        async with lock:
            results.append(record)
            flushed += 1
            if flushed >= 100:
                flush()
                flushed = 0
        pbar.update(1)

    with tqdm(total=len(records), desc=out_path.stem, unit="doc") as pbar:
        await asyncio.gather(*(process(r, pbar) for r in records))

    flush()
    failed = sum(1 for r in results if not r.get("html"))
    print(f"\nDone. {len(results)} documents -> {out_path}  ({failed} empty)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adversary", choices=["none", "partial"], required=True)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-chars", type=int, default=30_000,
                    help="the detector reads 8192 tokens; rewriting past that "
                         "costs money and changes nothing")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--print-prompt", action="store_true")
    args = ap.parse_args()

    prompt = system_prompt(args.adversary)
    if args.print_prompt:
        print(prompt)
        return

    records = json.loads(args.input.read_text(encoding="utf-8"))
    if args.max_items:
        records = records[: args.max_items]
    print(f"Loaded {len(records)} records from {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(records, args.output, prompt, args.concurrency, args.max_chars))


if __name__ == "__main__":
    main()
