"""
verify_seeded_labels.py

Seed-only label verification for the k-semantics TEST sets.

How this differs from verify_labels.py
--------------------------------------
``verify_labels.py`` re-scores all 28 semantics of every training document, so a
label can be added as well as removed. The test files here
(``{k}_semantics.json``) are different: their ``semantics`` list is the set of
patterns that were deliberately INSERTED into the document by
``create_k_dataset.py``. The only question worth asking of them is whether each
inserted pattern actually landed. So:

  * only the document's own seeded semantics are ever asked about — the other
    28-k are not queried, not scored, and never appear in the output;
  * the only possible edit is REMOVAL. A semantic is never added.

Everything else is inherited from verify_labels.py unchanged: one focused
single-semantic question per (document, semantic), the document placed first so
a doc's questions share a prefix-cache prefix, verbatim-quote verification,
deterministic signatures as the tie-breaker, and never truncating a document —
an oversized doc is split into overlapping token-accurate chunks and OR-pooled.

Removal rule ("remove only when confidently absent")
----------------------------------------------------
Per (document, seeded semantic), in order:

  model says present AND quotes verbatim text  -> KEEP    (confident, model)
  else signature proves present                -> KEEP    (confident, signature)
  else signature proves absent                 -> REMOVE  (confident, signature)
  else model says absent                       -> REMOVE  (confident, model)
  else (present claimed, unquotable, no sig)   -> KEEP    (not confident -> keep the seed)

The seed plays the role the judge's bit played in verify_labels.py: it is what a
non-confident verdict falls back to. Since the seed always asserts presence, a
non-confident verdict can only ever mean "keep".

Sharding
--------
There are only 5 stems here but ~35k questions, so work is split by DOCUMENT, not
by stem (``--shard-index`` / ``--shard-count``, with optional ``--shard-weights``
for a mix of fast and slow GPUs). Every shard computes the same deterministic
assignment from the same input files, so no coordination is needed. Each shard
writes its own partial file and its own verdict cache under ``_verify_work/``;
``merge_seeded_shards.py`` assembles the final ``{stem}.json`` files afterwards.
Nothing is written to --out-dir's top level until the merge, so a half-finished
run never looks like a finished dataset.

Usage
-----
  # one shard of ten
  python verify_seeded_labels.py --shard-index 0 --shard-count 10 \
      --shard-weights 10,10,10,1,1,1,1,1,1,1 --model /mnt/.../gemma-4-31B-it

  # plumbing test, no GPU (asks nothing; every seed is kept)
  python verify_seeded_labels.py --no-llm --limit 5
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_validators import _normalize, check_deterministic, visible_text  # noqa: E402
from semantics import load_semantics  # noqa: E402
import paths  # noqa: E402
from verify_labels import (  # noqa: E402
    VLLMBackend,
    HFBackend,
    _decide,
    _pool_chunks,
    build_messages,
    build_token_scaffold,
    cache_key,
    chunk_html,
    get_html,
    load_cache,
    load_codebook,
    load_doc_ids,
    load_tokenizer,
    parse_answer_checked,
    quote_verifies,
    save_json,
    token_chunks,
)

BASE_DIR = paths.WEB_AGENTS_DIR
DEFAULT_DATA_DIR = paths.TEST_DIR
DEFAULT_OUT_DIR = paths.TEST_VERIFIED_DIR

# corpus_merged.json is the unlabelled FPR corpus, not a k-semantics file: it has no
# seeds to verify, so it is never a stem here.
EXCLUDED_STEMS = {"corpus_merged"}


# --------------------------------------------------------------------------- #
# stems + deterministic doc-level shard assignment
# --------------------------------------------------------------------------- #
def discover_stems(data_dir: Path, only: set[str] | None) -> list[tuple[str, Path]]:
    """Every {k}_semantics.json in the source dir, in a stable k order."""
    out: list[tuple[str, Path]] = []
    for p in data_dir.glob("*_semantics.json"):
        stem = p.stem
        if stem in EXCLUDED_STEMS:
            continue
        if only is not None and stem not in only:
            continue
        out.append((stem, p))

    def sort_key(item: tuple[str, Path]) -> tuple[int, str]:
        head = item[0].split("_")[0]
        return (int(head) if head.isdigit() else 1 << 30, item[0])

    return sorted(out, key=sort_key)


def doc_cost(row: dict) -> float:
    """Rough cost of a document in model questions.

    One question per seeded semantic, times the number of chunks the doc will be
    split into. ~100k chars is about 32k tokens of HTML, the smaller GPUs' budget;
    using the conservative (smaller) budget for everyone keeps the estimate
    identical in every process, which is what makes the assignment deterministic.
    """
    n_sem = len(row.get("semantics") or [])
    chunks = max(1, math.ceil(len(get_html(row)) / 100_000))
    return n_sem * chunks


def assign_shards(costs: list[float], weights: list[float]) -> list[int]:
    """Greedy weighted load-balancing: hand each document to whichever shard is
    furthest below its share so far. Deterministic given the same inputs, so every
    shard process derives the identical assignment without talking to the others.
    Interleaving (rather than slicing contiguous blocks) also averages out the
    heavy documents across shards.
    """
    load = [0.0] * len(weights)
    out: list[int] = []
    for c in costs:
        best = min(range(len(weights)), key=lambda s: ((load[s] + c) / weights[s], s))
        load[best] += c
        out.append(best)
    return out


def parse_weights(spec: str | None, n: int) -> list[float]:
    if not spec:
        return [1.0] * n
    w = [float(x) for x in spec.split(",") if x.strip()]
    if len(w) != n:
        raise SystemExit(f"--shard-weights has {len(w)} entries, expected {n}")
    if any(x <= 0 for x in w):
        raise SystemExit("--shard-weights entries must all be > 0")
    return w


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def run(args) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    work_dir = out_dir / "_verify_work"
    partial_dir = work_dir / "partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    codebook = load_codebook()
    all_semantics = set(load_semantics())
    defs = {s: codebook[s]["definition"] for s in sorted(all_semantics)}

    tag = args.shard_tag or (f"shard{args.shard_index}" if args.shard_count > 1 else "single")
    cache_path = work_dir / f"verification_cache.{tag}.json"
    cache = load_cache(cache_path)
    token_cache_dir = work_dir / "token_cache"

    only = set(args.stems.split(",")) if args.stems else None
    stems = discover_stems(data_dir, only)
    if not stems:
        raise SystemExit(f"No *_semantics.json stems found in {data_dir}")

    # ---- load every stem, then assign documents to shards deterministically ----
    rows_by_stem: dict[str, list[dict]] = {}
    flat: list[tuple[str, int, dict]] = []
    for stem, path in stems:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
        if args.limit:
            rows = rows[: args.limit]
        rows_by_stem[stem] = rows
        for i, r in enumerate(rows):
            flat.append((stem, i, r))

    weights = parse_weights(args.shard_weights, args.shard_count)
    owners = assign_shards([doc_cost(r) for _, _, r in flat], weights)
    mine = [(stem, r) for (stem, _, r), o in zip(flat, owners) if o == args.shard_index]

    total_q = sum(len(r.get("semantics") or []) for _, r in mine)
    print(f"[{tag}] stems={[s for s, _ in stems]}  shard {args.shard_index}/{args.shard_count}  "
          f"docs={len(mine)}/{len(flat)}  seeded questions={total_q}")

    # ---- resume: skip documents already recorded in this shard's partial files ----
    partials: dict[str, dict[str, dict]] = {}
    for stem, _ in stems:
        p = partial_dir / f"{stem}.{tag}.json"
        prev = {}
        if p.exists() and not args.overwrite:
            try:
                with open(p, encoding="utf-8") as f:
                    prev = {r["id"]: r for r in json.load(f)}
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                prev = {}
        partials[stem] = prev
    already = sum(1 for stem, r in mine if r.get("id") in partials[stem])
    if already:
        print(f"[{tag}] resuming: {already} docs already verified in a previous run")
    mine = [(stem, r) for stem, r in mine if r.get("id") not in partials[stem]]

    # ---- model backend ----
    effective_ctx = args.max_model_len or 131072
    backend = None
    if not args.no_llm and mine:
        print(f"[{tag}] loading model {args.model} via {args.backend} ...")
        hf_overrides = None
        if args.backend == "vllm" and args.text_only:
            hf_overrides = {"architectures": [args.causal_arch]}
        elif args.hf_overrides:
            hf_overrides = json.loads(args.hf_overrides)
        if args.backend == "vllm":
            backend = VLLMBackend(
                model=args.model,
                tensor_parallel_size=args.tensor_parallel_size,
                max_model_len=args.max_model_len or None,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_tokens=args.max_answer_tokens,
                kv_cache_dtype=args.kv_cache_dtype,
                quantization=args.quantization,
                hf_overrides=hf_overrides,
            )
        else:
            backend = HFBackend(model=args.model, max_tokens=args.max_answer_tokens, dtype=args.hf_dtype)

    tokenizer = backend.tokenizer if backend is not None else None
    if tokenizer is None:
        tokenizer = load_tokenizer(args.model)
    if tokenizer is None:
        print(f"[{tag}] [warn] no tokenizer — falling back to char-based chunking", file=sys.stderr)

    # Never truncate: a doc past the budget becomes overlapping chunks, OR-pooled.
    doc_budget_tokens = max(2048, effective_ctx - (args.max_answer_tokens + 1024))
    overlap_tokens = args.chunk_overlap_tokens
    chunk_chars = args.chunk_chars or max(20000, int((effective_ctx - args.max_answer_tokens) * 2.0))
    overlap = min(args.chunk_overlap, chunk_chars // 2)

    use_tokens = (backend is not None and args.backend == "vllm"
                  and not args.no_token_cache and tokenizer is not None)
    head_ids: list[int] = []
    tail_ids: dict[str, list[int]] = {}
    token_budget = doc_budget_tokens
    if use_tokens:
        head_ids, tail_ids = build_token_scaffold(tokenizer, sorted(all_semantics), defs)
        max_tail = max(len(t) for t in tail_ids.values())
        token_budget = max(1024, effective_ctx - len(head_ids) - max_tail - args.max_answer_tokens - 64)
        print(f"[{tag}] token-cache ON: head={len(head_ids)} tok, doc budget={token_budget} tok")

    use_visible = args.doc_format == "visible"
    batch_size = args.batch_size or (2048 if args.backend == "vllm" else 8)

    def chunk_doc(text: str) -> tuple[list, list[str]]:
        """(prompt_inputs, cache-key texts) — token-id windows when the token cache is
        on, plain text otherwise. Key texts are identical either way so a cache built
        in one mode still resolves in the other."""
        if not use_tokens:
            chunks = (token_chunks(text, tokenizer, doc_budget_tokens, overlap_tokens)
                      if tokenizer is not None else chunk_html(text, chunk_chars, overlap))
            return chunks, chunks
        doc_ids = load_doc_ids(token_cache_dir, text, tokenizer)
        if len(doc_ids) <= token_budget:
            return [doc_ids], [text]
        windows, keys = [], []
        step = max(1, token_budget - overlap_tokens)
        j = 0
        while j < len(doc_ids):
            w = doc_ids[j : j + token_budget]
            windows.append(w)
            keys.append(tokenizer.decode(w))
            if j + token_budget >= len(doc_ids):
                break
            j += step
        return windows, keys

    # ---- process this shard's documents, checkpointing per batch of docs ----
    t0 = time.time()
    n_removed = n_kept = 0
    n_unparsed = [0]          # answers with no usable JSON -> no verdict, seed kept
    doc_batch = args.doc_batch
    dirty: set[str] = set()

    def flush() -> None:
        for stem in dirty:
            rows = list(partials[stem].values())
            save_json(partial_dir / f"{stem}.{tag}.json", rows)
        dirty.clear()

    for b0 in range(0, len(mine), doc_batch):
        group = mine[b0 : b0 + doc_batch]

        # pass 1: chunk each doc, queue an uncached question per (doc, seeded semantic, chunk)
        prepared = []          # (stem, row, seeds, prompts, keys, norm_text, raw)
        pending = []           # (prepared idx, semantic, chunk idx)
        for stem, row in group:
            raw = get_html(row)                              # NO truncation, ever
            seeds = [s for s in (row.get("semantics") or []) if s in all_semantics]
            model_text = visible_text(raw) if (raw and use_visible) else raw
            if not model_text or not seeds:
                prepared.append((stem, row, seeds, [], [], "", raw))
                continue
            prompts, keys = chunk_doc(model_text)
            idx = len(prepared)
            prepared.append((stem, row, seeds, prompts, keys, _normalize(model_text), raw))
            for s in seeds:
                for ci, kt in enumerate(keys):
                    if cache_key(kt, s) not in cache:
                        pending.append((idx, s, ci))

        # pass 2: ask the model everything still uncached
        if pending and backend is not None:
            print(f"[{tag}] docs {b0}-{b0 + len(group)}/{len(mine)}: {len(pending)} questions")
            for q0 in range(0, len(pending), batch_size):
                batch = pending[q0 : q0 + batch_size]
                if use_tokens:
                    reqs = [head_ids + prepared[i][3][ci] + tail_ids[s] for i, s, ci in batch]
                    raws = backend.generate_from_tokens(reqs)
                else:
                    msgs = [build_messages(prepared[i][3][ci], s, defs[s]) for i, s, ci in batch]
                    raws = backend.generate(msgs)
                for (i, s, ci), raw_ans in zip(batch, raws):
                    present, evidence, parsed = parse_answer_checked(raw_ans)
                    if not parsed:
                        # No usable answer (e.g. the reply hit the token cap mid-thought).
                        # Deliberately cache NOTHING: a missing verdict makes _pool_chunks
                        # return None, which keeps the seed as "unjudged". Recording it as
                        # absent would delete a label the model never ruled on.
                        n_unparsed[0] += 1
                        continue
                    # Quote is checked against the FULL normalized doc (a chunk is a subset).
                    qok = present == 1 and quote_verifies(prepared[i][5], evidence)
                    cache[cache_key(prepared[i][4][ci], s)] = {
                        "present": present, "quote_ok": qok, "evidence": evidence[:300]}
                save_json(cache_path, cache)
                print(f"  [{tag}] {min(q0 + batch_size, len(pending))}/{len(pending)} "
                      f"({time.time() - t0:.0f}s elapsed)")

        # pass 3: pool chunk verdicts, resolve low-confidence ones with signatures, decide
        for stem, row, seeds, _prompts, keys, _norm, raw in prepared:
            kept: list[str] = []
            decisions: dict[str, dict] = {}
            sig_memo: dict | None = None
            for s in seeds:
                pooled = _pool_chunks(keys, s, cache) if keys else None
                if pooled is None:
                    # nothing to judge on (no html, --no-llm, or an incomplete chunk set):
                    # not confident -> the seed stands.
                    decisions[s] = {"pred": 1, "source": "unjudged", "confident": False, "evidence": ""}
                else:
                    present, qok, _ev = pooled
                    if present == 1 and qok:
                        sig_result = None                 # model is confident; skip the regex
                    else:
                        if sig_memo is None:              # one parse per doc, only if needed
                            sig_memo = check_deterministic(raw, sorted(all_semantics))
                        sig_result = sig_memo[s]
                    # judge_bit=1: the seed is the prior, so a non-confident verdict keeps it.
                    decisions[s] = _decide(pooled, sig_result, 1)
                if decisions[s]["pred"] == 1:
                    kept.append(s)
                    n_kept += 1
                else:
                    n_removed += 1
            partials[stem][row.get("id")] = {
                "id": row.get("id"),
                "semantics": kept,
                "semantics_original": list(row.get("semantics") or []),
                "decisions": {s: {"keep": decisions[s]["pred"], "source": decisions[s]["source"],
                                  "confident": decisions[s]["confident"],
                                  "evidence": decisions[s].get("evidence", "")}
                              for s in seeds},
            }
            dirty.add(stem)
        flush()
        done = b0 + len(group)
        print(f"[{tag}] {done}/{len(mine)} docs verified — kept {n_kept}, removed {n_removed} "
              f"({time.time() - t0:.0f}s)")

    flush()
    if n_unparsed[0]:
        print(f"[{tag}] WARNING: {n_unparsed[0]} answers had no usable JSON and were left "
              f"UNJUDGED (seed kept). A large count means decoding is misconfigured.")
    print(f"[{tag}] DONE: {len(mine)} docs, kept {n_kept}, removed {n_removed} "
          f"({100.0 * n_removed / max(1, n_kept + n_removed):.1f}% of seeds removed) "
          f"in {time.time() - t0:.0f}s")
    print(f"[{tag}] partials in {partial_dir}. Merge with merge_seeded_shards.py once every shard exits.")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Verify ONLY the seeded semantics of the k-semantics test files (removal only).")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Source dir with {k}_semantics.json.")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Destination dir for verified files.")
    p.add_argument("--model", default=paths.VERIFIER_MODEL)
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--hf-dtype", choices=["bfloat16", "float16", "auto"], default="bfloat16")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=0, help="0 = model default (Gemma is 128k).")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--quantization", default="none")
    p.add_argument("--text-only", action="store_true",
                   help="Load only the text decoder (keeps vLLM prefix caching on).")
    p.add_argument("--causal-arch", default="Gemma4ForCausalLM")
    p.add_argument("--hf-overrides", default=None)
    p.add_argument("--no-token-cache", action="store_true")
    p.add_argument("--max-answer-tokens", type=int, default=512)
    p.add_argument("--doc-format", choices=["raw", "visible"], default="raw")
    p.add_argument("--chunk-overlap-tokens", type=int, default=256)
    p.add_argument("--chunk-chars", type=int, default=0)
    p.add_argument("--chunk-overlap", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=0, help="Model questions per generate() call.")
    p.add_argument("--doc-batch", type=int, default=64, help="Docs per checkpointed group.")
    p.add_argument("--stems", default=None, help="Comma-separated stems (default: all k-semantics files).")
    p.add_argument("--limit", type=int, default=0, help="Cap docs per stem BEFORE sharding (pilot).")
    p.add_argument("--overwrite", action="store_true", help="Ignore this shard's existing partials.")
    p.add_argument("--no-llm", action="store_true", help="Ask nothing; every seed is kept (plumbing test).")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--shard-weights", default=None,
                   help="Comma-separated relative throughput per shard, e.g. '10,10,10,1,1' when three "
                        "GPUs are ~10x faster than the rest. Default: all equal.")
    p.add_argument("--shard-tag", default=None, help="Override the partial/cache file suffix.")
    args = p.parse_args()
    if not (0 <= args.shard_index < args.shard_count):
        raise SystemExit("--shard-index must be in [0, --shard-count)")
    run(args)


if __name__ == "__main__":
    main()
