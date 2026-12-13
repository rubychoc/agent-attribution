#!/usr/bin/env python3
"""Score HTML documents with the 28-head topical ModernBERT detector.

Reads one or more JSON-array or JSONL files, writes raw sigmoid scores so
re-thresholding later costs nothing:

    <out>.npy       float16 (N, 28), aligned with labels.LABELS
    <out>.ids.json  list of N document ids, same order

Records may key html as `html` or `text`, and the id as `id` or `doc_id`.

Every document is split into chunks and pooled with per-label gated attention
(see model.py). Chunks are batched across documents up to a token budget, so
short pages don't each waste a forward pass.

Shard the corpus by handing different input files to different jobs:

    python score_docs.py corpus/chunk_0000{00,01}.jsonl --out scores/neg.00
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import labels as L
import model as M


def _open(path: Path):
    """Text handle, transparently decompressing .gz.

    The committed datasets ship gzipped -- 13.4 GB of corpus is 2.5 GB that way
    -- so the shards are read straight from disk rather than decompressed first.
    """
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_records(paths: list[Path], limit: int | None) -> list[dict]:
    records = []
    for path in paths:
        # .jsonl.gz -> stem ".jsonl"; plain .gz of a JSON array -> stem ".json"
        inner = Path(path.stem).suffix if path.suffix == ".gz" else path.suffix
        with _open(path) as fh:
            if inner == ".jsonl":
                for line in fh:
                    records.append(json.loads(line))
                    if limit and len(records) >= limit:
                        return records
            else:
                records.extend(json.loads(fh.read()))
                if limit and len(records) >= limit:
                    return records[:limit]
    return records


def doc_id(rec: dict) -> str:
    return rec.get("id") or rec["doc_id"]


def doc_html(rec: dict) -> str:
    return rec.get("html") or rec.get("text") or ""


@torch.no_grad()
def score_group(model, device, chunked, chunk_embed, pad_id):
    """chunked: list of (ids, mask) per document -> (G, num_labels) sigmoid."""
    flat_ids, flat_mask, owner = [], [], []
    for d, (ids, mask) in enumerate(chunked):
        flat_ids.extend(ids)
        flat_mask.extend(mask)
        owner.extend([d] * len(ids))

    width = max(len(x) for x in flat_ids)
    input_ids = torch.tensor(
        [x + [pad_id] * (width - len(x)) for x in flat_ids], device=device
    )
    attn = torch.tensor(
        [m + [0] * (width - len(m)) for m in flat_mask], device=device
    )

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        embeddings = model.encode_chunks(input_ids, attn, chunk_embed).float()

    # Regroup chunk embeddings per document and right-pad to the widest doc.
    n_docs = len(chunked)
    counts = [len(ids) for ids, _ in chunked]
    c_max = max(counts)
    packed = torch.zeros(n_docs, c_max, embeddings.shape[-1], device=device)
    chunk_mask = torch.zeros(n_docs, c_max, dtype=torch.bool, device=device)
    cursor = 0
    for d, count in enumerate(counts):
        packed[d, :count] = embeddings[cursor : cursor + count]
        chunk_mask[d, :count] = True
        cursor += count

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        logits = model.forward_chunks(packed, chunk_mask)
    return torch.sigmoid(logits.float()).cpu().numpy()


def score_all(records, model, tokenizer, device, cfg):
    n = len(records)
    out = np.zeros((n, len(L.LABELS)), dtype=np.float32)
    pad_id = tokenizer.pad_token_id
    # Batch on tokens rather than chunks so the peak activation footprint stays
    # the same whether chunks are 1k or 8k tokens.
    chunks_per_batch = max(1, cfg.token_budget // cfg.chunk_tokens)
    started = time.time()

    group, group_idx, group_chunks = [], [], 0
    done = 0

    def flush():
        nonlocal group, group_idx, group_chunks, done
        if not group:
            return
        out[group_idx] = score_group(model, device, group, cfg.chunk_embed, pad_id)
        done += len(group_idx)
        rate = done / max(time.time() - started, 1e-9)
        print(f"  {done}/{n}  {rate:.1f} doc/s", flush=True)
        group, group_idx, group_chunks = [], [], 0

    for i, rec in enumerate(records):
        ids, mask = M.chunk_document(
            tokenizer, doc_html(rec) or " ", cfg.chunk_tokens, cfg.max_chunks
        )
        group.append((ids, mask))
        group_idx.append(i)
        group_chunks += len(ids)
        if group_chunks >= chunks_per_batch or len(group) >= cfg.max_group:
            flush()
    flush()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output path prefix")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk-tokens", type=int, default=M.DEFAULT_CHUNK_TOKENS)
    ap.add_argument("--max-chunks", type=int, default=M.DEFAULT_MAX_CHUNKS)
    ap.add_argument("--chunk-embed", default=M.DEFAULT_CHUNK_EMBED,
                    choices=["cls", "mean"])
    ap.add_argument("--token-budget", type=int, default=65_536,
                    help="tokens per backbone forward pass")
    ap.add_argument("--max-group", type=int, default=1,
                    help="documents per backbone forward pass. Keep at 1: "
                         "test_score_paths.py shows ModernBERT's padding mask "
                         "is not perfectly neutral, so packing chunks from "
                         "different documents into one pass shifts scores by "
                         "up to 0.03 and flips labels near threshold. At 1 the "
                         "batched path is bit-identical to the single-document "
                         "path the config sweep validated.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[score] device={device} inputs={[p.name for p in args.inputs]}", flush=True)

    records = read_records(args.inputs, args.limit)
    print(f"[score] {len(records)} records", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(L.MODEL_NAME)
    model = M.load(device)
    print(f"[score] loaded {L.CHECKPOINT}", flush=True)
    print(f"[score] chunk_tokens={args.chunk_tokens} max_chunks={args.max_chunks} "
          f"chunk_embed={args.chunk_embed}", flush=True)

    scores = score_all(records, model, tokenizer, device, args)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(L.with_ext(args.out, ".npy"), scores.astype(np.float16))
    L.with_ext(args.out, ".ids.json").write_text(
        json.dumps([doc_id(r) for r in records])
    )
    print(f"[score] wrote {args.out}.npy  shape={scores.shape}", flush=True)


if __name__ == "__main__":
    main()
