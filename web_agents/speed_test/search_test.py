#!/usr/bin/env python3
"""
search_test.py  —  Canary search engine benchmark library

Engines
-------
Engine1  :  raw str.find  (character-level, no tokenisation required)
Engine2  :  exact token-ID subsequence match  (numpy-vectorised)

Typical usage
-------------
    from pathlib import Path
    from search_test import CorpusLoader, Engine1, Engine2, BenchmarkRunner

    loader = CorpusLoader()
    corpus = loader.load(Path("/data/canary"), max_docs=2000)
    corpus.tokenize()                # build token index for Engine 2

    runner = BenchmarkRunner(corpus, engines=[Engine1(), Engine2()])
    results = runner.run(n_searches=100, seed=42)
    print(runner.summary(results).to_string())

Diverse data
------------
The loader auto-detects the text field from each JSON document.  It tries the
keys listed in ``CorpusLoader.text_fields`` in priority order, then falls back
to joining ``messages[*].content`` for conversational / chat data.  Override
the default field list via ``CorpusLoader(text_fields=[...])``.

Supported JSON shapes
    HTML / web  : {"processed_html": "...", "canaries": [{"value": "..."}]}
    Plain text  : {"text": "...", "canaries": [...]}
    Conversational : {"messages": [{"role": "user", "content": "..."}, ...],
                      "canaries": [...]}
"""

from __future__ import annotations

import bisect
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import tiktoken
from tqdm.auto import tqdm


# ── Constants ──────────────────────────────────────────────────────────────────

DEFAULT_TEXT_FIELDS: list[str] = ["user_text", "processed_html", "text", "content", "body", "messages"]


# ── Internal helpers ───────────────────────────────────────────────────────────

def _extract_text(
    obj: dict,
    text_fields: list[str],
    message_field: str,
    message_content_field: str,
) -> str:
    """Extract a plain-text string from a parsed JSON document.

    Priority
    1. First non-empty string value found under any key in *text_fields*.
    2. Concatenation of *message_content_field* values from *message_field*
       (handles chat / conversational JSON format).

    Returns ``""`` if no usable text is found.
    """
    for fld in text_fields:
        val = obj.get(fld)
        if isinstance(val, str) and val.strip():
            return val

    # Conversational fallback: join all message contents
    messages = obj.get(message_field)
    if isinstance(messages, list):
        parts = [
            m.get(message_content_field, "")
            for m in messages
            if isinstance(m, dict)
        ]
        joined = "\n".join(p for p in parts if p.strip())
        if joined:
            return joined

    return ""


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    """Result of a single engine search for one canary."""
    engine_name: str
    canary: str
    occurrences: int
    match_docs: list[str]
    search_time_s: float

    @property
    def recalled(self) -> bool:
        return self.occurrences > 0


# ── Corpus ─────────────────────────────────────────────────────────────────────

class Corpus:
    """Raw and (optionally) tokenised view of a loaded document collection.

    Build via :class:`CorpusLoader`.  Call :meth:`tokenize` before using
    any token-based engine (:class:`Engine2`).

    Attributes
    ----------
    raw               : joined corpus string (docs separated by "\\n")
    raw_bytes         : UTF-8 bytes of *raw*
    doc_ids           : per-document identifier
    doc_char_starts   : char offset of each document in *raw*
    canary_list       : sorted list of canary strings found in the data
    corpus_tokens     : flat np.int32 token array  (set after tokenize())
    doc_token_starts  : exact token index where each document starts
    enc               : tiktoken Encoding used for tokenisation
    """

    def __init__(
        self,
        raw: str,
        doc_ids: list[str],
        doc_char_starts: list[int],
        canary_list: list[str],
    ) -> None:
        self.raw = raw
        self.raw_bytes: bytes = raw.encode("utf-8")
        self.doc_ids = doc_ids
        self.doc_char_starts = doc_char_starts
        self.canary_list = canary_list

        # Populated lazily by tokenize()
        self.enc: tiktoken.Encoding | None = None
        self.corpus_tokens: np.ndarray | None = None
        self.doc_token_starts: list[int] | None = None
        self._tokenizer_name: str | None = None

    # ── read-only properties ─────────────────────────────────────────────────

    @property
    def n_docs(self) -> int:
        return len(self.doc_ids)

    @property
    def size_mb(self) -> float:
        return len(self.raw_bytes) / 1_000_000

    @property
    def n_tokens(self) -> int:
        if self.corpus_tokens is None:
            raise RuntimeError("Corpus not tokenised yet.  Call corpus.tokenize() first.")
        return len(self.corpus_tokens)

    @property
    def is_tokenized(self) -> bool:
        return self.corpus_tokens is not None

    # ── tokenisation ────────────────────────────────────────────────────────

    def tokenize(self, tokenizer: str = "gpt-4o") -> float:
        """Tokenise the corpus and build exact per-document token offsets.

        Each document is tokenised individually via ``encode_ordinary_batch``
        so that ``doc_token_starts`` contains precise token indices — no linear
        interpolation.  This is correct for any mix of HTML, plain text, or
        conversational data regardless of per-document token density.

        Parameters
        ----------
        tokenizer : tiktoken model name (default ``"gpt-4o"``).

        Returns
        -------
        Wall-clock seconds taken.  Subsequent calls with the same tokenizer
        are no-ops and return ``0.0``.
        """
        if self.is_tokenized and self._tokenizer_name == tokenizer:
            return 0.0

        enc = tiktoken.encoding_for_model(tokenizer)
        n = self.n_docs

        # Slice raw corpus back into per-doc strings, preserving the "\n"
        # separator that was appended to every non-final document at load time.
        # doc_char_starts[i+1] points to the first char of doc i+1, which is
        # immediately after the separator of doc i.
        doc_texts: list[str] = []
        for i in range(n):
            start = self.doc_char_starts[i]
            end = self.doc_char_starts[i + 1] if i < n - 1 else len(self.raw)
            doc_texts.append(self.raw[start:end])

        t0 = time.perf_counter()
        with tqdm(total=n, desc="Tokenising", unit="doc", leave=False) as pbar:
            per_doc_toks: list[list[int]] = enc.encode_ordinary_batch(doc_texts)
            pbar.update(n)
        elapsed = time.perf_counter() - t0

        doc_token_starts: list[int] = []
        all_flat: list[int] = []
        offset = 0
        for toks in per_doc_toks:
            doc_token_starts.append(offset)
            all_flat.extend(toks)
            offset += len(toks)

        self.enc = enc
        self.corpus_tokens = np.array(all_flat, dtype=np.int32)
        self.doc_token_starts = doc_token_starts
        self._tokenizer_name = tokenizer

        return elapsed

    def __repr__(self) -> str:
        tok_info = f", {self.n_tokens:,} tokens" if self.is_tokenized else ""
        return (
            f"Corpus(docs={self.n_docs:,}, size={self.size_mb:.1f} MB{tok_info})"
        )


# ── CorpusLoader ───────────────────────────────────────────────────────────────

class CorpusLoader:
    """Load a document collection from a folder of JSON files.

    Text extraction handles three document shapes automatically:

    * **HTML / web** — reads ``processed_html`` (or another key in
      *text_fields*).
    * **Plain text** — reads ``text``, ``content``, or ``body``.
    * **Conversational** — joins ``messages[*].content``.

    Canary strings are collected from two shapes automatically:

    * ``canary_values`` — a flat ``list[str]``  (new conversational format)
    * ``canaries[*].value`` — a list of objects with a ``value`` key (HTML / web format)

    Both shapes may be present; values from both are merged.

    Parameters
    ----------
    text_fields :
        Ordered list of JSON keys tried to extract document text.
        Defaults to ``["user_text", "processed_html", "text", "content", "body"]``.
    message_field :
        Key for the messages list in conversational data (default ``"messages"``).
    message_content_field :
        Key inside each message dict for its text (default ``"content"``).
    doc_id_field :
        JSON key used as the document identifier.  Falls back to the file stem
        or ``"conv_id"`` then ``"doc_id"`` for list-format files.
    canary_field :
        JSON key for the list-of-objects canary format (default ``"canaries"``).
    canary_value_field :
        Key inside each canary object for the string value (default ``"value"``).
    canary_values_field :
        JSON key for the flat-list canary format (default ``"canary_values"``).
    """

    def __init__(
        self,
        text_fields: list[str] | None = None,
        message_field: str = "messages",
        message_content_field: str = "content",
        doc_id_field: str = "doc_id",
        canary_field: str = "canaries",
        canary_value_field: str = "value",
        canary_values_field: str = "canary_values",
    ) -> None:
        self.text_fields = text_fields or list(DEFAULT_TEXT_FIELDS)
        self.message_field = message_field
        self.message_content_field = message_content_field
        self.doc_id_field = doc_id_field
        self.canary_field = canary_field
        self.canary_value_field = canary_value_field
        self.canary_values_field = canary_values_field

    # ── private helpers ────────────────────────────────────────────────────

    def _extract_canaries(self, obj: dict) -> list[str]:
        """Return all canary strings from *obj*, supporting both data shapes."""
        values: list[str] = []
        # Shape 1: flat list of strings  (new conversational format)
        flat = obj.get(self.canary_values_field)
        if isinstance(flat, list):
            for v in flat:
                if isinstance(v, str) and v:
                    values.append(v)
        # Shape 2: list of objects with a value key  (HTML / web format)
        objs = obj.get(self.canary_field)
        if isinstance(objs, list):
            for c in objs:
                if isinstance(c, dict):
                    v = c.get(self.canary_value_field)
                    if isinstance(v, str) and v:
                        values.append(v)
        return values

    def _extract_doc_id(self, obj: dict, fallback: str) -> str:
        """Return a document identifier, trying several common key names."""
        for key in ("conv_id", self.doc_id_field):
            val = obj.get(key)
            if val is not None:
                return str(val)
        return fallback

    def _parse_item(
        self, obj: dict, fallback_id: str
    ) -> tuple[str, str, list[str]] | None:
        """Parse one JSON document object.

        Returns ``(doc_id, text, canaries)`` or ``None`` if no text.
        """
        text = _extract_text(
            obj,
            self.text_fields,
            self.message_field,
            self.message_content_field,
        )
        if not text:
            return None
        doc_id   = self._extract_doc_id(obj, fallback_id)
        canaries = self._extract_canaries(obj)
        return doc_id, text, canaries

    # ------------------------------------------------------------------
    # Public type alias for an item tuple
    # ------------------------------------------------------------------
    # (doc_id, text, canaries)
    Item = tuple[str, str, list[str]]

    def load_items(
        self,
        source: Path | str | list[Path | str],
        glob: str = "*.json",
        exclude_suffix: str = "paraphrased.json",
        shuffle: bool = True,
        shuffle_seed: int | None = None,
        verbose: bool = True,
    ) -> "list[CorpusLoader.Item]":
        """Load ALL documents from *source* into a shuffled item list.

        Returns a list of ``(doc_id, text, canaries)`` tuples with no
        truncation applied.  Call :meth:`build_corpus` on a slice of this
        list to create a :class:`Corpus` of any desired size — loading the
        data only once.

        Parameters
        ----------
        source :
            One path, or a list of paths (mixed types allowed).
        glob :
            Glob pattern for directory mode (default ``"*.json"``).
        exclude_suffix :
            Files ending with this string are skipped (directory mode).
        shuffle :
            Shuffle the item pool (default ``True``).
        shuffle_seed :
            Seed for the shuffle RNG.  ``None`` → non-deterministic.
        verbose :
            Print progress information.
        """
        sources: list[Path] = (
            [Path(source)]
            if isinstance(source, (str, Path))
            else [Path(p) for p in source]
        )

        all_items: list[CorpusLoader.Item] = []  # (doc_id, text, canaries)

        for src in sources:
            if verbose:
                print(f"Loading {src} …")

            if src.is_file():
                # ── Single JSON file containing a list of documents ────────
                with src.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, list):
                    raise ValueError(
                        f"{src} is a file but its JSON root is not a list.  "
                        "Pass a directory of per-document JSON files, or a "
                        "single JSON file whose root value is a list."
                    )
                for i, obj in enumerate(
                    tqdm(data, desc=src.name, unit="doc", disable=not verbose)
                ):
                    parsed = self._parse_item(obj, fallback_id=f"{src.stem}_{i}")
                    if parsed is not None:
                        all_items.append(parsed)

            else:
                # ── Directory of per-document JSON files ──────────────────
                json_files = sorted(
                    p for p in src.glob(glob)
                    if not p.name.endswith(exclude_suffix)
                )
                for path in tqdm(
                    json_files, desc=src.name, unit="file", disable=not verbose
                ):
                    with path.open("r", encoding="utf-8") as fh:
                        obj = json.load(fh)
                    parsed = self._parse_item(obj, fallback_id=path.stem)
                    if parsed is not None:
                        all_items.append(parsed)

        if verbose:
            n_src = len(sources)
            src_label = "source" if n_src == 1 else f"{n_src} sources"
            print(f"  Total documents loaded: {len(all_items):,}  (from {src_label})")

        if shuffle and len(all_items) > 1:
            import random as _random
            rng = _random.Random(shuffle_seed)
            rng.shuffle(all_items)

        return all_items

    def build_corpus(
        self,
        items: "list[CorpusLoader.Item]",
        verbose: bool = True,
    ) -> Corpus:
        """Build a :class:`Corpus` from a list of ``(doc_id, text, canaries)`` items.

        Typically called after slicing the list returned by :meth:`load_items`
        to the desired size.
        """
        doc_texts: list[str] = []
        doc_ids: list[str] = []
        doc_char_starts: list[int] = []
        canary_set: set[str] = set()
        char_offset = 0
        for doc_id, text, canaries in items:
            doc_char_starts.append(char_offset)
            doc_texts.append(text)
            doc_ids.append(doc_id)
            char_offset += len(text) + 1
            canary_set.update(canaries)

        corpus_raw  = "\n".join(doc_texts)
        canary_list = sorted(canary_set)

        if verbose:
            size_mb = len(corpus_raw.encode("utf-8")) / 1_000_000
            print(f"  Documents : {len(doc_ids):,}")
            print(f"  Canaries  : {len(canary_list):,}")
            print(f"  Corpus    : {size_mb:.2f} MB  ({len(corpus_raw):,} chars)")

        return Corpus(
            raw=corpus_raw,
            doc_ids=doc_ids,
            doc_char_starts=doc_char_starts,
            canary_list=canary_list,
        )

    def load(
        self,
        source: Path | str | list[Path | str],
        max_docs: int | None = None,
        glob: str = "*.json",
        exclude_suffix: str = "paraphrased.json",
        shuffle: bool = True,
        shuffle_seed: int | None = None,
        verbose: bool = True,
    ) -> Corpus:
        """Load up to *max_docs* documents into a :class:`Corpus`.

        Convenience wrapper around :meth:`load_items` + :meth:`build_corpus`.
        For sweeping multiple sizes over the same data, call
        :meth:`load_items` once and pass slices to :meth:`build_corpus`.
        """
        items = self.load_items(
            source,
            glob=glob,
            exclude_suffix=exclude_suffix,
            shuffle=shuffle,
            shuffle_seed=shuffle_seed,
            verbose=verbose,
        )
        if max_docs is not None:
            items = items[:max_docs]
        return self.build_corpus(items, verbose=verbose)


# ── Engines ────────────────────────────────────────────────────────────────────

class Engine1:
    """Engine 1 — raw character search via Python's ``str.find``.

    No tokenisation required.  CPython's C implementation uses an optimised
    Boyer-Moore-Horspool algorithm.  ``search_time_s`` is pure search time.
    """

    name: str = "Engine1: Raw Char"

    def search(self, corpus: Corpus, canary: str) -> SearchResult:
        match_docs: list[str] = []
        t0 = time.perf_counter()

        start = 0
        while True:
            pos = corpus.raw.find(canary, start)
            if pos == -1:
                break
            doc_idx = bisect.bisect_right(corpus.doc_char_starts, pos) - 1
            match_docs.append(corpus.doc_ids[doc_idx])
            start = pos + len(canary)  # non-overlapping matches

        return SearchResult(
            engine_name=self.name,
            canary=canary,
            occurrences=len(match_docs),
            match_docs=match_docs,
            search_time_s=time.perf_counter() - t0,
        )


class Engine2:
    """Engine 2 — exact token-ID subsequence match (numpy-vectorised).

    Requires a tokenised corpus (call ``corpus.tokenize()`` before use).

    ``search_time_s`` includes canary tokenisation (an inherent per-search
    cost for this engine) but not corpus tokenisation.
    """

    name: str = "Engine2: Token (exact)"

    def search(self, corpus: Corpus, canary: str) -> SearchResult:
        if not corpus.is_tokenized:
            raise RuntimeError(
                "Corpus is not tokenised.  Call corpus.tokenize() first."
            )

        t0 = time.perf_counter()

        # Tokenise the canary with the same encoder and mode as the corpus.
        ctoks = np.array(corpus.enc.encode_ordinary(canary), dtype=np.int32)
        m = len(ctoks)
        n = len(corpus.corpus_tokens)

        if m == 0:
            match_tok_starts: list[int] = []
        elif m == 1:
            match_tok_starts = list(np.where(corpus.corpus_tokens == ctoks[0])[0])
        else:
            max_start = n - m + 1
            if max_start <= 0:
                match_tok_starts = []
            else:
                candidates = np.where(corpus.corpus_tokens[:max_start] == ctoks[0])[0]
                if len(candidates) == 0:
                    match_tok_starts = []
                else:
                    indices = candidates[:, None] + np.arange(m, dtype=np.intp)
                    mask = np.all(corpus.corpus_tokens[indices] == ctoks, axis=1)
                    match_tok_starts = list(candidates[mask])

        match_docs = [
            corpus.doc_ids[bisect.bisect_right(corpus.doc_token_starts, ts) - 1]
            for ts in match_tok_starts
        ]

        return SearchResult(
            engine_name=self.name,
            canary=canary,
            occurrences=len(match_docs),
            match_docs=match_docs,
            search_time_s=time.perf_counter() - t0,
        )


# ── BenchmarkRunner ────────────────────────────────────────────────────────────


class BenchmarkRunner:
    """Run N canary searches across multiple engines and aggregate results.

    Parameters
    ----------
    corpus :
        Loaded (and tokenised if using Engine2) corpus.
    engines :
        List of engine instances.  Each must expose a
        ``search(corpus, canary) -> SearchResult`` method and a ``name`` attribute.
    canary_list :
        Canaries to sample from.  Defaults to ``corpus.canary_list``.
    """

    def __init__(
        self,
        corpus: Corpus,
        engines: list,
        canary_list: list[str] | None = None,
    ) -> None:
        self.corpus = corpus
        self.engines = engines
        self.canary_list = canary_list if canary_list is not None else corpus.canary_list
        if not self.canary_list:
            raise ValueError(
                "No canaries available.  Supply a non-empty canary_list."
            )

    def run(
        self,
        n_searches: int,
        seed: int | None = None,
        with_replacement: bool = True,
        detail_path: "Path | None" = None,
        flush_every: int = 50,
        extra_fields: "dict | None" = None,
    ) -> list[dict]:
        """Sample *n_searches* canaries and run every engine on each one.

        Parameters
        ----------
        n_searches :
            Number of canary searches to perform.
        seed :
            Random seed for reproducibility.  ``None`` → non-deterministic.
        with_replacement :
            If ``True`` (default), canaries may repeat across searches.
            Set to ``False`` for sampling without replacement (requires
            ``n_searches ≤ len(canary_list)``).
        detail_path :
            Optional path to a newline-delimited JSON file (``.jsonl``) where
            one record per (canary × engine) is appended incrementally.  The
            file is created (or appended to) on first flush.  Pass this to
            accumulate per-canary timing data for later std-deviation analysis.
        flush_every :
            Number of *canaries* (not records) between incremental flushes to
            *detail_path*.  Remaining records are always flushed at the end.
            Default: 50.
        extra_fields :
            Optional dict of extra key/value pairs merged into every detail
            record (e.g. ``{"run": "size_5000", "n_docs": 5000}``).

        Returns
        -------
        A list of dicts, one per search.  Each dict maps engine name →
        :class:`SearchResult` and also contains the key ``"canary"`` with the
        sampled canary string.
        """
        rng = random.Random(seed)

        if with_replacement:
            canaries = [rng.choice(self.canary_list) for _ in range(n_searches)]
        else:
            if n_searches > len(self.canary_list):
                raise ValueError(
                    f"n_searches={n_searches} exceeds canary_list size="
                    f"{len(self.canary_list)}.  Use with_replacement=True."
                )
            canaries = rng.sample(self.canary_list, n_searches)

        _detail_buf: list[dict] = []
        _extra = extra_fields or {}

        def _flush_detail() -> None:
            if detail_path is None or not _detail_buf:
                return
            detail_path.parent.mkdir(parents=True, exist_ok=True)
            with detail_path.open("a", encoding="utf-8") as _f:
                for _rec in _detail_buf:
                    _f.write(json.dumps(_rec) + "\n")
            _detail_buf.clear()

        results: list[dict] = []
        self._n_mismatches = 0
        self._n_checked = 0  # searches where all engines recalled (eligible for doc check)
        for i, canary in enumerate(canaries, 1):
            row: dict = {"canary": canary}
            for engine in self.engines:
                row[engine.name] = engine.search(self.corpus, canary)
            results.append(row)

            # ── record per-canary timing detail ──────────────────────────
            if detail_path is not None:
                for engine in self.engines:
                    sr: SearchResult = row[engine.name]
                    record: dict = {
                        "engine": engine.name,
                        "canary": canary,
                        "search_time_ms": sr.search_time_s * 1000,
                        "recalled": int(sr.recalled),
                        "occurrences": sr.occurrences,
                    }
                    record.update(_extra)
                    _detail_buf.append(record)
                if i % flush_every == 0:
                    _flush_detail()

            # ── per-search sanity check ───────────────────────────────────
            # Only compare doc sets when every engine found at least one match.
            # A recall disagreement (some found nothing) is tracked separately
            # in the recall rate.
            doc_sets = {
                e.name: frozenset(row[e.name].match_docs)
                for e in self.engines
            }
            # If at least 2 engines recalled, compare only the engines that recalled.
            recalled_sets = {name: ds for name, ds in doc_sets.items() if len(ds) > 0}
            if len(recalled_sets) >= 2:
                self._n_checked += 1
                recalled_names = list(recalled_sets.keys())
                ref_name = recalled_names[0]
                ref_docs = recalled_sets[ref_name]
                mismatch = any(
                    recalled_sets[name] != ref_docs for name in recalled_names[1:]
                )
                if mismatch:
                    self._n_mismatches += 1
                    # \n keeps the warning from being overwritten by the
                    # progress line that follows.
                    print(f"\n  [search {i}/{n_searches}] DOC MISMATCH  canary={canary!r}")
                    for eng_name, docs in recalled_sets.items():
                        print(f"    {eng_name}: {sorted(docs)}")

            if i % 10 == 0 or i == n_searches:
                print(f"  [{i}/{n_searches}] searches done", end="\r", flush=True)

        _flush_detail()  # flush any remaining records
        print()  # newline after the in-place progress line
        if self._n_checked == 0:
            print("  (no search had all engines recall — doc check skipped)")
        elif self._n_mismatches:
            print(
                f"  !! {self._n_mismatches}/{self._n_checked} checked searches "
                "had doc-set mismatches !!"
            )
        else:
            print(
                f"  ✓ {self._n_checked}/{n_searches} checked searches: "
                "doc sets agree across all engines"
            )
        return results

    def summary(self, results: list[dict]) -> pd.DataFrame:
        """Aggregate results into a per-engine summary DataFrame.

        Rows
        ----
        Recall rate          : fraction of searches where occurrences > 0
        Mean occurrences     : average number of matches per search
        Mean search time (ms): average wall time per search (ms)
        Total search time (s): cumulative wall time across all N searches
        Doc-set mismatches   : mismatches / searches where all engines recalled
                               (populated after run(); shows N/A if run() not called)
        """
        if not results:
            return pd.DataFrame()

        rows: dict[str, list] = {
            "Recall rate": [],
            "Mean occurrences": [],
            "Mean search time (ms)": [],
            "Total search time (s)": [],
            "Doc-set mismatches": [],
        }

        for engine in self.engines:
            sr_list: list[SearchResult] = [r[engine.name] for r in results]
            n = len(sr_list)
            total_time = sum(sr.search_time_s for sr in sr_list)
            total_occ = sum(sr.occurrences for sr in sr_list)
            n_recalled = sum(sr.recalled for sr in sr_list)

            rows["Recall rate"].append(f"{n_recalled / n:.1%}")
            rows["Mean occurrences"].append(f"{total_occ / n:.2f}")
            rows["Mean search time (ms)"].append(f"{1000 * total_time / n:.4f}")
            rows["Total search time (s)"].append(f"{total_time:.4f}")

        # Mismatch count is recorded per-search during run(); reuse it here.
        n_mis = getattr(self, "_n_mismatches", None)
        n_chk = getattr(self, "_n_checked", None)
        mismatch_str = f"{n_mis} / {n_chk}" if n_mis is not None else "N/A"
        for _ in self.engines:
            rows["Doc-set mismatches"].append(mismatch_str)

        return pd.DataFrame(rows, index=[e.name for e in self.engines])


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run canary search benchmark from the command line."
    )
    parser.add_argument(
        "source", type=Path, nargs="+",
        help="One or more sources: a folder of per-document JSON files, or a "
             "single JSON file whose root is a list (conversational format). "
             "Multiple paths are merged into one corpus.",
    )
    parser.add_argument(
        "--max-docs", type=int, default=10000, metavar="N",
        help="Maximum documents to load (default: 10000)",
    )
    parser.add_argument(
        "--n-searches", type=int, default=50, metavar="N",
        help="Number of canary searches to run (default: 50)",
    )
    parser.add_argument(
        "--tokenizer", default="gpt-4o",
        help="tiktoken model name for Engine 2 (default: gpt-4o)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for canary sampling",
    )
    parser.add_argument(
        "--engine", choices=["1", "2", "all"], default="all",
        help="Which engine(s) to run (default: all)",
    )
    args = parser.parse_args()

    loader = CorpusLoader()
    corpus = loader.load(args.source, max_docs=args.max_docs)

    need_tokenize = args.engine in ("2", "all")
    if need_tokenize:
        print("Tokenising corpus …")
        tok_time = corpus.tokenize(args.tokenizer)
        print(f"  Done in {tok_time:.2f} s  ({corpus.n_tokens:,} tokens)")

    engines: list = []
    if args.engine in ("1", "all"):
        engines.append(Engine1())
    if args.engine in ("2", "all"):
        engines.append(Engine2())

    runner = BenchmarkRunner(corpus, engines=engines)
    print(f"\nRunning {args.n_searches} searches …")
    results = runner.run(args.n_searches, seed=args.seed)

    print("\n── Summary " + "─" * 50)
    print(runner.summary(results).to_string())
