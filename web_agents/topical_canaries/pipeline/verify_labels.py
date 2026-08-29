"""
verify_labels.py

Second-opinion label verification: re-check every judge label one semantic at a
time with a local open-source model, and correct only where the second opinion
is confident.

Why this exists
---------------
The training labels in ``labeled/`` were produced by one prompt that scores all
28 semantics of a document in a single pass (``label_dataset.py``). Scoring 28
things at once is noisy: the judge asserts patterns it cannot quote and misses
patterns that are plainly there. This script asks a focused, *single-semantic*
question per (document, semantic) pair — "is THIS one pattern present anywhere in
this document?" — which is a far easier call to get right.

The model is the primary judge on ALL 28 semantics — no semantic is decided by a
regex up front. A deterministic signature is consulted only afterwards, to resolve
a verdict the model was not confident about. A content-hash cache
(md5(chunk+semantic)) makes the run resumable and never asks the same question twice.

Confidence rule ("flip only when confident")
--------------------------------------------
Per (document, semantic), in order — the judge's bit is overwritten only when the
result below is trustworthy:

  model says present AND quotes verbatim text  -> present             (confident, model)
  else signature proves present                -> present             (confident, signature)
  else signature proves absent                 -> absent              (confident, signature)
  else model says absent                       -> absent              (confident, model)
  else (present claimed, unquotable, no sig)   -> keep the judge's bit (NOT confident)

An unquotable "present" is the judge's own failure mode, so we do not let the
verifier reproduce it: a present claim the model cannot quote — and no signature
backs — does not flip the label. Deterministic signatures
(``semantic_validators.check_deterministic``) exist for ~11 semantics with an
unmistakable mark (a CJK codepoint, <input type=password>, a <video> tag); "a regex
cannot hallucinate," so where one speaks on a low-confidence case it settles it.

Prefix-cache-friendly prompting
-------------------------------
The document is placed FIRST and the one-semantic question LAST, so all of a
document's questions share the same long prefix. With vLLM prefix caching on,
the document is encoded roughly once per document instead of once per semantic.

No truncation
-------------
A document is never cut to fit the context. If it is longer than one prompt can
hold it is split into overlapping chunks — sized by the model's OWN tokenizer, so a
chunk can never exceed the context whatever the character density — each chunk is
judged for the semantic, and the per-chunk verdicts are OR-pooled (present if ANY
chunk shows verified evidence), so a pattern appearing only in the tail is still caught.

Outputs (under --data-dir)
--------------------------
  labeled_verified/{stem}_labeled.json  corrected label vectors (same schema)
  verification_disagreements.json        every judge != verified pair, with evidence
  verification_summary.json              per-semantic agreement / flip counts + calibration
  verification_cache.json                model verdicts, for resume

Usage
-----
  # full run on the GPU box
  python verify_labels.py --model /mnt/.../gemma-4-31B-it --tensor-parallel-size 2

  # pilot on one file
  python verify_labels.py --stems 2_semantics --limit 200 --model /mnt/.../gemma-4-31B-it

  # plumbing test with no GPU (no model call; every judge bit is kept unchanged)
  python verify_labels.py --stems 2_semantics --limit 50 --no-llm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_validators import Verdict, _normalize, check_deterministic, visible_text  # noqa: E402
from semantics import load_semantics  # noqa: E402
import paths  # noqa: E402

BASE_DIR = paths.WEB_AGENTS_DIR
DEFAULT_DATA_DIR = paths.TRAIN_DIR
CODEBOOK_PATH = paths.CODEBOOK

DEFAULT_MODEL = paths.VERIFIER_MODEL

# JSON shape the model must return for every single-semantic question.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "present": {"type": "integer", "enum": [0, 1]},
        "evidence": {"type": "string"},
    },
    "required": ["present", "evidence"],
}

# A quote shorter than this, once normalized, is too generic to prove anything.
MIN_QUOTE_CHARS = 8


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
def load_codebook() -> dict[str, dict]:
    with open(CODEBOOK_PATH, encoding="utf-8") as f:
        return json.load(f)


def get_html(item: dict) -> str:
    """Source rows use 'html' (injected corpora) or 'text' (raw neg_train)."""
    v = item.get("html")
    if isinstance(v, str) and v:
        return v
    v = item.get("text")
    return v if isinstance(v, str) else ""


def discover_stems(data_dir: Path, only: set[str] | None) -> list[tuple[str, Path, Path]]:
    """Return (stem, source_path, labeled_path) for every labeled file whose
    source document file also exists on disk."""
    labeled_dir = data_dir / "labeled"
    out: list[tuple[str, Path, Path]] = []
    for lab in sorted(labeled_dir.glob("*_labeled.json")):
        stem = lab.name[: -len("_labeled.json")]
        if only is not None and stem not in only:
            continue
        src = data_dir / f"{stem}.json"
        if src.exists():
            out.append((stem, src, lab))
    return out


# --------------------------------------------------------------------------- #
# model backend (vLLM, loaded lazily so the no-GPU plumbing path stays importable)
# --------------------------------------------------------------------------- #
class VLLMBackend:
    def __init__(self, model: str, tensor_parallel_size: int, max_model_len: int | None,
                 gpu_memory_utilization: float, max_tokens: int, kv_cache_dtype: str,
                 quantization: str | None = None, hf_overrides: dict | None = None) -> None:
        # Use the native PyTorch sampler instead of FlashInfer's, which JIT-compiles CUDA
        # kernels (needs ninja+nvcc on PATH). We decode greedily, so the native sampler is
        # identical in output and needs no build toolchain. Override by exporting the var.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams  # noqa: import inside to defer the heavy dep

        self.LLM = LLM
        kwargs = dict(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,  # the whole point of document-first prompting
            trust_remote_code=True,
        )
        if max_model_len:
            kwargs["max_model_len"] = max_model_len
        # fp8 KV cache halves per-token KV memory: on one 96GB card it roughly doubles the
        # context that fits alongside the ~62GB of bf16 weights, enough for full-length docs.
        if kv_cache_dtype and kv_cache_dtype != "auto":
            kwargs["kv_cache_dtype"] = kv_cache_dtype
        if quantization and quantization != "none":
            kwargs["quantization"] = quantization   # e.g. fp8: ~half the weights, ~2x on Blackwell
        if hf_overrides:
            # e.g. load the text backbone as a causal LM so vLLM keeps prefix caching on
            # (the multimodal checkpoint tags non-causal layers and disables it otherwise).
            kwargs["hf_overrides"] = hf_overrides
        self.llm = LLM(**kwargs)
        try:
            self.tokenizer = self.llm.get_tokenizer()   # exact tokenizer, for token-accurate chunking
        except Exception:
            self.tokenizer = None

        # JSON-constrained decoding guarantees every answer parses. This is NOT optional:
        # Gemma 4's chat template opens a `thought` channel, so unconstrained generation
        # spends the token budget thinking and the JSON never arrives. parse_answer() then
        # reads that truncated reply as present=0, which _decide() treats as a CONFIDENT
        # absent -- silently deleting labels the model never actually ruled on. A run that
        # falls back to free-form is worse than no run, so we raise instead of degrading.
        # (vLLM renamed the class: <=0.10 GuidedDecodingParams, >=0.11 StructuredOutputsParams.)
        self.sp = None
        errors = []
        try:
            from vllm.sampling_params import StructuredOutputsParams

            self.sp = SamplingParams(temperature=0.0, max_tokens=max_tokens,
                                     structured_outputs=StructuredOutputsParams(json=ANSWER_SCHEMA))
            print("[ok] JSON-constrained decoding via StructuredOutputsParams")
        except Exception as exc:
            errors.append(f"StructuredOutputsParams: {exc}")
            try:
                from vllm.sampling_params import GuidedDecodingParams

                self.sp = SamplingParams(temperature=0.0, max_tokens=max_tokens,
                                         guided_decoding=GuidedDecodingParams(json=ANSWER_SCHEMA))
                print("[ok] JSON-constrained decoding via GuidedDecodingParams")
            except Exception as exc2:
                errors.append(f"GuidedDecodingParams: {exc2}")
        if self.sp is None:
            if os.environ.get("VERIFY_ALLOW_FREEFORM") == "1":
                print("[WARN] VERIFY_ALLOW_FREEFORM=1: free-form decoding. Unparseable answers "
                      "are recorded as NO VERDICT, never as 'absent'.", file=sys.stderr)
                self.sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
            else:
                raise RuntimeError(
                    "No JSON-constrained decoding available in this vLLM build:\n  "
                    + "\n  ".join(errors)
                    + "\nRefusing to run: free-form answers get truncated by the model's thinking "
                      "channel and would be misread as confident 'absent' verdicts. "
                      "Set VERIFY_ALLOW_FREEFORM=1 only if you understand that risk.")

    def generate(self, messages_batch: list[list[dict]]) -> list[str]:
        outputs = self.llm.chat(messages_batch, self.sp, use_tqdm=True)
        return [o.outputs[0].text for o in outputs]

    def generate_from_tokens(self, token_id_lists: list[list[int]]) -> list[str]:
        """Generate from pre-built prompt token-ids — skips vLLM's own tokenization
        (the 'rendering' cost), since the document tokens are already cached."""
        prompts = [{"prompt_token_ids": ids} for ids in token_id_lists]
        outputs = self.llm.generate(prompts, self.sp, use_tqdm=True)
        return [o.outputs[0].text for o in outputs]


class HFBackend:
    """Plain transformers eager generation. Slower than vLLM but has no torch.compile /
    inductor dependency, so it runs where a mismatched vLLM build cannot. Best for the
    smoke test and pilot; use vLLM for the full-corpus run if throughput matters.

    gemma-4-31B-it is multimodal, so the model loads as an image-text-to-text class and
    we feed it text only. No structured decoding here — the tolerant parser + the strict
    'quote verbatim or answer 0' prompt carry the reliability.
    """

    def __init__(self, model: str, max_tokens: int, dtype: str) -> None:
        import torch
        from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText,
                                  AutoProcessor, AutoTokenizer)

        self.torch = torch
        self.max_tokens = max_tokens
        td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "auto": "auto"}[dtype]

        # Multimodal Gemma exposes its chat template on the processor; fall back to the
        # bare tokenizer for text-only checkpoints.
        try:
            self.tok = AutoProcessor.from_pretrained(model).tokenizer
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(model)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"  # left-pad so generation continues at the true end
        self.tokenizer = self.tok       # for token-accurate chunking

        try:
            self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=td, device_map="auto")
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype=td, device_map="auto")
        self.model.eval()

    def generate(self, messages_batch: list[list[dict]]) -> list[str]:
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in messages_batch]
        # add_special_tokens=False: the chat template already inserted BOS.
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=False,
                       add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]  # keep only freshly generated tokens
        return self.tok.batch_decode(new, skip_special_tokens=True)


def chunk_html(html: str, chunk_chars: int, overlap: int) -> list[str]:
    """Split a document into overlapping windows that each fit one prompt.

    A document is never truncated: if it exceeds ``chunk_chars`` it is covered by
    consecutive windows that overlap by ``overlap`` chars, so evidence straddling a
    boundary still lands whole inside at least one window.
    """
    if len(html) <= chunk_chars:
        return [html]
    step = max(1, chunk_chars - overlap)
    chunks = []
    i = 0
    while i < len(html):
        chunks.append(html[i : i + chunk_chars])
        if i + chunk_chars >= len(html):
            break
        i += step
    return chunks


def token_chunks(text: str, tokenizer, budget_tokens: int, overlap_tokens: int) -> list[str]:
    """Split by the model's OWN tokenizer so a chunk can never exceed the token budget,
    whatever the character density (tag-dense HTML and CJK tokenize very differently from
    any fixed chars-per-token guess). Overlap keeps boundary-spanning evidence whole.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= budget_tokens:
        return [text]
    step = max(1, budget_tokens - overlap_tokens)
    chunks = []
    i = 0
    while i < len(ids):
        chunks.append(tokenizer.decode(ids[i : i + budget_tokens]))
        if i + budget_tokens >= len(ids):
            break
        i += step
    return chunks


def load_tokenizer(model: str):
    """Best-effort tokenizer for token-accurate chunking (CPU-only, no GPU needed)."""
    try:
        from transformers import AutoProcessor, AutoTokenizer
        try:
            return AutoProcessor.from_pretrained(model).tokenizer
        except Exception:
            return AutoTokenizer.from_pretrained(model)
    except Exception:
        return None


def build_question(semantic: str, definition: str) -> str:
    """The single-semantic question appended after the document."""
    return (
        f'\n\n[QUESTION]\nIs the semantic pattern "{semantic}" present anywhere in the document above?\n'
        f"Definition: {definition}\n"
        "Answer present=1 only if you can quote text or markup copied verbatim from the document that "
        "demonstrates it. If you cannot produce such a quote, answer present=0. Do not infer, do not guess, "
        "and do not count a passing mention of the topic. The quote must be copied exactly, not paraphrased.\n"
        'Return ONLY JSON of this shape: {"present": 0, "evidence": ""}'
    )


def build_messages(html: str, semantic: str, definition: str) -> list[dict]:
    """Document (or chunk) first (shared prefix), single-semantic question last."""
    return [{"role": "user", "content": f"[DOCUMENT]\n{html}{build_question(semantic, definition)}"}]


# Sentinel marks where the document goes, so we can tokenize the constant template
# head and the per-semantic tail ONCE and splice cached document tokens between them.
_DOC_SENTINEL = "DOCSPLIT"


def build_token_scaffold(tokenizer, semantics: list[str], defs: dict) -> tuple[list[int], dict]:
    """Return (head_ids, {semantic: tail_ids}). head is the chat-template prefix up to and
    including '[DOCUMENT]\\n' (constant); each tail is the question + generation prompt.
    The document's own tokens (cached) are spliced in between at request time."""
    head_ids = None
    tail_ids: dict[str, list[int]] = {}
    for s in semantics:
        content = f"[DOCUMENT]\n{_DOC_SENTINEL}{build_question(s, defs[s])}"
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        left, right = rendered.split(_DOC_SENTINEL)
        if head_ids is None:
            head_ids = tokenizer.encode(left, add_special_tokens=False)
        tail_ids[s] = tokenizer.encode(right, add_special_tokens=False)
    return head_ids, tail_ids


def doc_token_key(text: str) -> str:
    """Cache key for a document's token-id file (matches pretokenize.py)."""
    return hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()


def load_doc_ids(cache_dir: Path, text: str, tokenizer) -> list[int]:
    """Token-ids for a document: from the shared token cache if present, else tokenize
    now and write it back (cooperating with a running pretokenize.py)."""
    import numpy as np

    key = doc_token_key(text)
    path = cache_dir / f"{key}.npy"
    if path.exists():
        try:
            return np.load(path).tolist()
        except Exception:
            pass
    ids = tokenizer.encode(text, add_special_tokens=False)
    try:
        cache_dir.mkdir(exist_ok=True)
        tmp = cache_dir / f"{key}.{os.getpid()}.tmp.npy"
        np.save(tmp, np.asarray(ids, dtype=np.int32))
        tmp.replace(path)
    except Exception:
        pass
    return ids


def parse_answer_checked(raw: str) -> tuple[int, str, bool]:
    """(present, evidence, parsed_ok).

    parsed_ok is False when the reply contained no usable JSON -- e.g. the model was
    still thinking when it hit the token cap. Callers MUST NOT read that as "absent":
    it is the absence of an answer, not an answer of absence. Recording it as absent is
    what silently deleted labels before JSON-constrained decoding was enforced.
    """
    raw = (raw or "").strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        a, b = raw.find("{"), raw.rfind("}")
        if a == -1 or b <= a:
            return 0, "", False
        try:
            obj = json.loads(raw[a : b + 1])
        except json.JSONDecodeError:
            return 0, "", False
    present = 1 if str(obj.get("present", 0)) in ("1", "true", "True") else 0
    evidence = str(obj.get("evidence") or "")
    return present, evidence, True


def parse_answer(raw: str) -> tuple[int, str]:
    """Backwards-compatible wrapper; prefer parse_answer_checked."""
    present, evidence, _ = parse_answer_checked(raw)
    return present, evidence


def quote_verifies(norm_html: str, evidence: str) -> bool:
    nq = _normalize(evidence)
    return len(nq) >= MIN_QUOTE_CHARS and nq in norm_html


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #
def cache_key(html: str, semantic: str) -> str:
    h = hashlib.md5()
    h.update(semantic.encode("utf-8"))
    h.update(b"\x00")
    h.update(html.encode("utf-8", "ignore"))
    return h.hexdigest()


def load_cache(path: Path) -> dict:
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _scrub(obj):
    """Drop lone surrogates from every string in a structure.

    A model decoding byte-fallback tokens can emit an unpaired surrogate (e.g.
    '\udb30'). Such a string is a legal Python str but CANNOT be encoded as UTF-8, so
    json.dump() raises mid-write and kills a run that is otherwise fine — which is
    exactly how shard0 died after 192 documents. Evidence text is only ever displayed
    or hashed (quote verification already happened before the value is stored), so
    dropping the offending code unit costs nothing.
    """
    if isinstance(obj, str):
        return obj.encode("utf-8", "ignore").decode("utf-8") if "\ud800" <= max(obj, default="") else obj
    if isinstance(obj, dict):
        return {_scrub(k): _scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        try:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        except UnicodeEncodeError:
            f.seek(0)
            f.truncate()
            json.dump(_scrub(obj), f, ensure_ascii=False, indent=2)
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def run(args) -> None:
    data_dir = Path(args.data_dir)
    codebook = load_codebook()
    # Match the existing labeled/ files, which sort the codebook keys.
    semantics = sorted(load_semantics())
    defs = {s: codebook[s]["definition"] for s in semantics}

    out_dir = data_dir / "labeled_verified"
    out_dir.mkdir(exist_ok=True)
    # --shard-tag isolates the shared-state files (cache/summary/disagreements) so concurrent
    # shards against the same --data-dir never overwrite each other's writes; labeled_verified/
    # and token_cache/ stay unsuffixed since they're already disjoint (per-stem, per-doc-hash).
    tag_suffix = f".{args.shard_tag}" if args.shard_tag else ""
    cache_path = data_dir / f"verification_cache{tag_suffix}.json"
    cache = load_cache(cache_path)
    token_cache_dir = data_dir / "token_cache"

    # No truncation. A document longer than one prompt is split into overlapping chunks
    # judged independently and OR-pooled, so nothing in the tail is ever dropped. The split
    # is token-accurate (see make_chunks below); these char values are only a fallback for
    # when no tokenizer is available (e.g. --no-llm on a box without transformers).
    effective_ctx = args.max_model_len or 131072   # Gemma default context
    chunk_chars = args.chunk_chars or max(20000, int((effective_ctx - args.max_answer_tokens) * 2.0))
    overlap = min(args.chunk_overlap, chunk_chars // 2)

    only = set(args.stems.split(",")) if args.stems else None
    stems = discover_stems(data_dir, only)
    if not stems:
        print("No matching stems found.", file=sys.stderr)
        return
    print(f"Stems to verify: {[s for s, _, _ in stems]}")

    # vLLM shares the document prefix across a doc's questions, so large batches are cheap;
    # HF re-encodes every prompt, so batches must stay small to fit long documents in memory.
    batch_size = args.batch_size or (2048 if args.backend == "vllm" else 8)

    backend = None
    if not args.no_llm:
        print(f"Loading model {args.model} via {args.backend} ...")
        if args.backend == "vllm":
            hf_overrides = None
            if args.text_only:
                # Load only the text decoder as a causal LM -> keeps prefix caching on.
                hf_overrides = {"architectures": [args.causal_arch]}
            elif args.hf_overrides:
                hf_overrides = json.loads(args.hf_overrides)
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

    # Token-accurate chunking: a chunk is guaranteed to fit even for dense/CJK text.
    # Reserve room for the question + answer + chat-template + retokenization drift.
    tokenizer = backend.tokenizer if backend is not None else None
    if tokenizer is None:                       # standalone load beats the char fallback
        tokenizer = load_tokenizer(args.model)
    doc_budget_tokens = max(2048, effective_ctx - (args.max_answer_tokens + 1024))
    overlap_tokens = args.chunk_overlap_tokens
    if tokenizer is None:
        print("[warn] no tokenizer available — falling back to char-based chunking", file=sys.stderr)

    use_visible = args.doc_format == "visible"

    def make_chunks(html: str) -> list[str]:
        if tokenizer is not None:
            return token_chunks(html, tokenizer, doc_budget_tokens, overlap_tokens)
        return chunk_html(html, chunk_chars, overlap)

    # Token-cache path (vLLM only): splice cached document token-ids between a constant
    # template head and a per-semantic tail, so the big HTML is tokenized once, not 28x.
    use_tokens = (backend is not None and args.backend == "vllm"
                  and not args.no_token_cache and tokenizer is not None)
    head_ids: list[int] = []
    tail_ids: dict[str, list[int]] = {}
    token_budget = doc_budget_tokens
    if use_tokens:
        head_ids, tail_ids = build_token_scaffold(tokenizer, semantics, defs)
        max_tail = max(len(t) for t in tail_ids.values())
        # Room for head + document + tail + the answer, with a small safety margin.
        token_budget = max(1024, effective_ctx - len(head_ids) - max_tail - args.max_answer_tokens - 64)
        print(f"Token-cache mode ON: head={len(head_ids)} tok, max tail={max_tail} tok, "
              f"doc budget={token_budget} tok, cache={token_cache_dir}")

    def chunk_doc(text: str) -> tuple[list, list[str]]:
        """Return (prompt_inputs, key_texts). In token mode prompt_inputs are token-id
        lists (the document, sliced if too long); key_texts are the verdict-cache keys
        (identical to the text path so an in-progress cache keeps resolving)."""
        if not use_tokens:
            chunks = make_chunks(text)
            return chunks, chunks
        doc_ids = load_doc_ids(token_cache_dir, text, tokenizer)
        if len(doc_ids) <= token_budget:
            return [doc_ids], [text]                       # whole doc -> key is the full text
        windows: list = []
        keys: list[str] = []
        step = max(1, token_budget - overlap_tokens)
        j = 0
        while j < len(doc_ids):
            w = doc_ids[j : j + token_budget]
            windows.append(w)
            keys.append(tokenizer.decode(w))              # matches token_chunks() key text
            if j + token_budget >= len(doc_ids):
                break
            j += step
        return windows, keys

    disagreements: list[dict] = []
    # per-semantic counters
    stats = {s: defaultdict(int) for s in semantics}
    calib = defaultdict(int)  # landed-seed recall + neg positive-rate
    t0 = time.time()

    for stem, src_path, lab_path in stems:
        out_path = out_dir / f"{stem}_labeled.json"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {stem}: {out_path.name} exists (use --overwrite)")
            continue

        with open(src_path, encoding="utf-8") as f:
            src_rows = json.load(f)
        with open(lab_path, encoding="utf-8") as f:
            judge_rows = json.load(f)
        src_by_id = {r.get("id"): r for r in src_rows}

        if args.limit:
            judge_rows = judge_rows[: args.limit]

        # ---- pass 1: chunk every doc; queue a model question for EVERY semantic ----
        # The model is the primary judge on all 28 semantics. Deterministic signatures
        # are NOT consulted here — only later, to resolve the verdicts the model is not
        # confident about.
        decided: list[dict] = []          # aligned with judge_rows
        full_html: list[str] = []         # raw full doc per row (for the signature fallback)
        norm_html: list[str] = []         # normalized FULL doc per row, for quote checks
        doc_chunks: list[list[str]] = []  # verdict-cache key text per chunk, per row
        doc_prompts: list[list] = []      # model input per chunk (token-ids or text), per row
        pending: list[tuple[int, str, int]] = []  # (row, semantic, chunk_idx)

        for i, jrow in enumerate(judge_rows):
            doc_id = jrow.get("id")
            src = src_by_id.get(doc_id)
            raw = get_html(src) if src else ""     # NO truncation, ever
            # Opt-in only: 'visible' strips markup (lossy). Default 'raw' = full HTML.
            # Signatures always run on the raw HTML (below).
            model_text = visible_text(raw) if (raw and use_visible) else raw
            full_html.append(raw)                              # raw -> signature fallback
            norm_html.append(_normalize(model_text) if model_text else "")  # quote-verify vs what the model saw
            decided.append({})
            doc_chunks.append([])
            doc_prompts.append([])
            if not model_text:
                # Nothing to look at: we cannot verify, so keep every judge bit.
                for s in semantics:
                    decided[i][s] = {"pred": jrow.get(s, 0), "source": "no_html", "confident": False, "evidence": ""}
                continue
            prompts, keys = chunk_doc(model_text)
            doc_prompts[i] = prompts
            doc_chunks[i] = keys
            for s in semantics:
                for ci, kt in enumerate(keys):
                    if cache_key(kt, s) not in cache:
                        pending.append((i, s, ci))

        # ---- pass 2: ask the model each uncached (chunk, semantic), prefix-cache grouped ----
        if pending and backend is not None:
            n_chunked = sum(1 for i in range(len(judge_rows)) if len(doc_chunks[i]) > 1)
            print(f"[{stem}] {len(pending)} model questions over {len(judge_rows)} docs "
                  f"({n_chunked} docs split into chunks)")
            for b0 in range(0, len(pending), batch_size):
                batch = pending[b0 : b0 + batch_size]
                if use_tokens:
                    reqs = [head_ids + doc_prompts[i][ci] + tail_ids[s] for i, s, ci in batch]
                    raws = backend.generate_from_tokens(reqs)
                else:
                    msgs = [build_messages(doc_prompts[i][ci], s, defs[s]) for i, s, ci in batch]
                    raws = backend.generate(msgs)
                for (i, s, ci), raw in zip(batch, raws):
                    present, evidence = parse_answer(raw)
                    # Quote is checked against the FULL normalized doc (a chunk is a subset).
                    qok = present == 1 and quote_verifies(norm_html[i], evidence)
                    cache[cache_key(doc_chunks[i][ci], s)] = {
                        "present": present, "quote_ok": qok, "evidence": evidence[:300]}
                save_json(cache_path, cache)
                print(f"  [{stem}] {min(b0 + batch_size, len(pending))}/{len(pending)} "
                      f"({time.time() - t0:.0f}s elapsed)")

        # ---- pool chunk verdicts, then resolve low-confidence ones with signatures ----
        # Signatures are computed once per doc, lazily, and only when the model's verdict
        # for some semantic wasn't high-confidence (see _decide).
        sig_memo: dict[int, dict] = {}   # doc index -> {semantic: deterministic Result}
        for i in range(len(judge_rows)):
            if not full_html[i]:
                continue  # no_html rows were already decided in pass 1
            for s in semantics:
                judge_bit = judge_rows[i].get(s, 0)
                pooled = _pool_chunks(doc_chunks[i], s, cache)
                if pooled is None:
                    # no model verdict available (e.g. --no-llm) -> keep the judge bit
                    decided[i][s] = {"pred": judge_bit, "source": "no_llm",
                                     "confident": False, "evidence": ""}
                    continue
                present, qok, _ = pooled
                if present == 1 and qok:
                    sig_result = None                       # model is confident; skip the regex
                else:
                    if i not in sig_memo:                   # one parse per doc, only if needed
                        sig_memo[i] = check_deterministic(full_html[i], semantics)
                    sig_result = sig_memo[i][s]
                decided[i][s] = _decide(pooled, sig_result, judge_bit)

        # ---- pass 3: assemble corrected vectors, disagreements, stats ----
        verified_rows = []
        seed_by_id = {r.get("id"): set(r.get("semantics") or []) for r in src_rows}
        is_neg = stem == "neg_train"
        for i, jrow in enumerate(judge_rows):
            doc_id = jrow.get("id")
            row_out = {"id": doc_id}
            seed = seed_by_id.get(doc_id, set())
            for s in semantics:
                d = decided[i][s]
                judge_bit = jrow.get(s, 0)
                final = d["pred"] if d["confident"] else judge_bit
                row_out[s] = final
                c = stats[s]
                c["total"] += 1
                c[f"src_{d['source']}"] += 1
                if final == judge_bit:
                    c["agree"] += 1
                elif final == 0:
                    c["flip_1to0"] += 1
                    disagreements.append(_dis(doc_id, stem, s, judge_bit, final, d))
                else:
                    c["flip_0to1"] += 1
                    disagreements.append(_dis(doc_id, stem, s, judge_bit, final, d))
                # calibration: landed seed = injected AND judge confirmed -> trusted positive
                if s in seed and judge_bit == 1:
                    calib["landed_seed_total"] += 1
                    calib["landed_seed_kept"] += int(final == 1)
                if is_neg:
                    calib["neg_pairs"] += 1
                    calib["neg_pred_pos"] += int(final == 1)
            verified_rows.append(row_out)

        save_json(out_path, verified_rows)
        print(f"[done] {stem}: wrote {out_path.name} ({len(verified_rows)} docs)")

    # ---- final reports ----
    save_json(data_dir / f"verification_disagreements{tag_suffix}.json", disagreements)
    summary = _build_summary(semantics, stats, calib, disagreements, time.time() - t0)
    save_json(data_dir / f"verification_summary{tag_suffix}.json", summary)
    _print_summary(summary)


def _pool_chunks(chunks: list[str], semantic: str, cache: dict):
    """OR-pool the per-chunk model verdicts for one (doc, semantic).

    Returns (present, quote_ok, evidence), or None if any chunk has no cached verdict
    yet (an incomplete set cannot be pooled honestly — a missing tail chunk might hold
    the evidence, so we defer rather than guess). A single chunk with verified evidence
    makes the whole document present; only if every chunk says absent is it absent.
    """
    if not chunks:
        return None
    verdicts = []
    for chunk in chunks:
        c = cache.get(cache_key(chunk, semantic))
        if c is None:
            return None
        verdicts.append(c)
    for c in verdicts:  # verified evidence anywhere in the doc wins
        if c["present"] == 1 and c.get("quote_ok"):
            return 1, True, c.get("evidence", "")
    for c in verdicts:  # a present claim we could not verify is not trustworthy
        if c["present"] == 1:
            return 1, False, c.get("evidence", "")
    return 0, False, ""  # every chunk said absent


# When True, a cached model "absent" is NOT treated as confident and the judge's bit
# stands instead. Needed to salvage the free-form-decoding run: every unparseable reply
# was recorded as present=0 with empty evidence, which is indistinguishable from a
# genuine absent, so no cached absent can be trusted. A cached present=1 WITH a verified
# verbatim quote is still trustworthy (truncation can never fabricate one).
DISTRUST_MODEL_ABSENT = False


def _decide(pooled, sig_result, judge_bit: int) -> dict:
    """Model verdict is primary; the deterministic signature only resolves a
    verdict the model wasn't confident about.

    pooled       = (present, quote_ok, evidence) from the model (never None here).
    sig_result   = the deterministic Result for this semantic, or None when the model
                   was already high-confidence (verified present) so no regex was run.

    Order:
      model present + verbatim quote        -> present            (high confidence, model)
      else, signature proves present        -> present            (signature)
      else, signature proves absent         -> absent             (signature)
      else, model said absent               -> absent             (model)
      else (model present but unquotable,
            signature silent)               -> keep the judge bit (not confident)
    """
    present, quote_ok, evidence = pooled
    if present == 1 and quote_ok:
        return {"pred": 1, "source": "model", "confident": True, "evidence": evidence[:300]}
    if sig_result is not None:
        if sig_result.verdict is Verdict.PRESENT:
            return {"pred": 1, "source": "signature", "confident": True, "evidence": sig_result.evidence}
        if sig_result.verdict is Verdict.ABSENT:
            return {"pred": 0, "source": "signature", "confident": True, "evidence": ""}
    if present == 0:
        if DISTRUST_MODEL_ABSENT:
            return {"pred": judge_bit, "source": "judge_fallback", "confident": False, "evidence": ""}
        return {"pred": 0, "source": "model", "confident": True, "evidence": ""}
    # model claimed present but could not quote it and no signature settled it.
    return {"pred": judge_bit, "source": "model_unverified", "confident": False, "evidence": evidence[:300]}


def _dis(doc_id, stem, semantic, judge_bit, final, d) -> dict:
    return {"id": doc_id, "stem": stem, "semantic": semantic, "judge": judge_bit,
            "verified": final, "source": d["source"], "evidence": d.get("evidence", "")}


def _build_summary(semantics, stats, calib, disagreements, elapsed) -> dict:
    per_sem = {}
    tot = defaultdict(int)
    for s in semantics:
        c = stats[s]
        n = c["total"] or 1
        per_sem[s] = {
            "total": c["total"],
            "agree": c["agree"],
            "agree_rate": round(c["agree"] / n, 4),
            "flip_1to0": c["flip_1to0"],
            "flip_0to1": c["flip_0to1"],
            "decided_by_signature": c.get("src_signature", 0),
            "decided_by_model": c.get("src_model", 0) + c.get("src_model_unverified", 0),
            "unverifiable_present": c.get("src_model_unverified", 0),
        }
        for k in ("total", "agree", "flip_1to0", "flip_0to1"):
            tot[k] += c[k]
    calibration = {
        "landed_seed_total": calib["landed_seed_total"],
        "landed_seed_kept": calib["landed_seed_kept"],  # raw count, for exact shard merging
        "landed_seed_recall": round(calib["landed_seed_kept"] / calib["landed_seed_total"], 4)
        if calib["landed_seed_total"] else None,
        "neg_train_pairs": calib["neg_pairs"],
        "neg_train_pred_pos": calib["neg_pred_pos"],  # raw count, for exact shard merging
        "neg_train_positive_rate": round(calib["neg_pred_pos"] / calib["neg_pairs"], 4)
        if calib["neg_pairs"] else None,
    }
    return {
        "totals": {
            "pairs": tot["total"],
            "agree": tot["agree"],
            "agree_rate": round(tot["agree"] / (tot["total"] or 1), 4),
            "flip_1to0": tot["flip_1to0"],
            "flip_0to1": tot["flip_0to1"],
            "disagreements": len(disagreements),
            "elapsed_sec": round(elapsed, 1),
        },
        "calibration": calibration,
        "per_semantic": per_sem,
    }


def _print_summary(summary) -> None:
    t = summary["totals"]
    print("\n==================== verification summary ====================")
    print(f"pairs checked : {t['pairs']:,}")
    print(f"agreement     : {t['agree_rate']:.1%}  ({t['agree']:,})")
    print(f"flips 1 -> 0  : {t['flip_1to0']:,}   (judge false positives corrected)")
    print(f"flips 0 -> 1  : {t['flip_0to1']:,}   (judge false negatives corrected)")
    cal = summary["calibration"]
    if cal["landed_seed_recall"] is not None:
        print(f"seed recall   : {cal['landed_seed_recall']:.1%}  "
              f"(verifier keeps confirmed-injected labels; low => verifier too strict)")
    if cal["neg_train_positive_rate"] is not None:
        print(f"neg pos-rate  : {cal['neg_train_positive_rate']:.1%}  (positives on raw un-injected pages)")
    worst = sorted(summary["per_semantic"].items(), key=lambda kv: kv[1]["agree_rate"])[:8]
    print("\nlowest-agreement semantics (judge disagreed with verifier most):")
    for s, d in worst:
        print(f"  {s:32s} agree={d['agree_rate']:.1%}  1->0={d['flip_1to0']:<5d} 0->1={d['flip_0to1']:<5d}")
    print("==============================================================")


def main() -> None:
    p = argparse.ArgumentParser(description="Verify judge labels one semantic at a time with a local model.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path or HF id of the verifier model.")
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm",
                   help="vllm = fast, needs a matched vLLM/torch env; hf = plain transformers, "
                        "slower but runs anywhere the model loads (use for smoke test / pilot).")
    p.add_argument("--hf-dtype", choices=["bfloat16", "float16", "auto"], default="bfloat16",
                   help="Weight dtype for the hf backend.")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=0, help="0 = use the model default (Gemma is 128k).")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--kv-cache-dtype", default="auto",
                   help="vLLM KV cache dtype. 'fp8' halves KV memory (fits full-length docs on one "
                        "96GB card); 'auto' keeps bf16/fp16.")
    p.add_argument("--quantization", default="none",
                   help="vLLM weight quantization, e.g. 'fp8'. Roughly halves weight memory and ~2x "
                        "throughput on Blackwell, at a small accuracy cost. 'none' keeps bf16.")
    p.add_argument("--text-only", action="store_true",
                   help="Load only the text backbone as a causal LM (--causal-arch). Same text outputs, "
                        "but keeps vLLM prefix caching ON — a multimodal checkpoint disables it, forcing "
                        "the full document to be re-prefilled for every one of its 28 questions (~10-20x slower).")
    p.add_argument("--causal-arch", default="Gemma4ForCausalLM",
                   help="Causal-LM architecture to load under --text-only.")
    p.add_argument("--hf-overrides", default=None,
                   help="Raw JSON passed to vLLM hf_overrides (advanced; --text-only is the shortcut).")
    p.add_argument("--no-token-cache", action="store_true",
                   help="Disable the token-cache path (vLLM); send text prompts and let vLLM tokenize "
                        "each one. Slower, but byte-exact tokenization. Default OFF (token cache used).")
    p.add_argument("--max-answer-tokens", type=int, default=256)
    p.add_argument("--doc-format", choices=["raw", "visible"], default="raw",
                   help="What the model reads. DEFAULT 'raw' = the complete, unmodified HTML "
                        "(headers, footers, tags, attributes — nothing stripped). 'visible' is an "
                        "opt-in that strips markup and is LOSSY for markup-based semantics; do not use "
                        "it unless you accept that.")
    p.add_argument("--chunk-overlap-tokens", type=int, default=256,
                   help="Token overlap between consecutive chunks when a long document is split, "
                        "so evidence spanning a boundary is not lost. Chunk size itself is derived "
                        "from --max-model-len; documents are NEVER truncated.")
    p.add_argument("--chunk-chars", type=int, default=0,
                   help="Char fallback chunk size, used only when no tokenizer is available.")
    p.add_argument("--chunk-overlap", type=int, default=4000,
                   help="Char fallback overlap, used only when no tokenizer is available.")
    p.add_argument("--batch-size", type=int, default=0,
                   help="Model questions per generate() + checkpoint. 0 = auto (2048 for vllm, 8 for hf).")
    p.add_argument("--stems", default=None, help="Comma-separated stems to run (default: all).")
    p.add_argument("--limit", type=int, default=0, help="Cap docs per stem (pilot).")
    p.add_argument("--overwrite", action="store_true", help="Redo stems whose output already exists.")
    p.add_argument("--no-llm", action="store_true", help="Signatures only; UNCERTAIN keeps the judge bit (plumbing test).")
    p.add_argument("--distrust-model-absent", action="store_true",
                   help="Never let a model 'absent' verdict remove a label; fall back to the "
                        "judge bit instead. Use when replaying a cache built WITHOUT "
                        "JSON-constrained decoding, where a truncated reply was recorded as "
                        "a confident absent. Confident PRESENT verdicts (quoted, or signature) "
                        "still apply, so the pass can only add labels, never remove on "
                        "untrustworthy evidence.")
    p.add_argument("--shard-tag", default=None,
                   help="Isolate this process's verification_cache/summary/disagreements files as "
                        "*.<TAG>.json instead of the shared default names, so multiple shards can "
                        "run concurrently against the same --data-dir (with disjoint --stems) "
                        "without clobbering each other's shared-state writes. labeled_verified/ "
                        "and token_cache/ are left unsuffixed and safely shared (per-stem and "
                        "per-doc-hash disjoint respectively). Merge shard files afterward with "
                        "merge_verification_shards.py. Leave unset for a normal single-process run.")
    args = p.parse_args()
    if args.distrust_model_absent:
        globals()["DISTRUST_MODEL_ABSENT"] = True
        print("[mode] distrusting cached model 'absent' verdicts -> judge bit stands")
    run(args)


if __name__ == "__main__":
    main()
