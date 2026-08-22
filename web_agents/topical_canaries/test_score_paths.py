#!/usr/bin/env python3
"""Check the batched scorer against the single-document path.

score_docs.py packs chunks from several documents into one backbone pass and
regroups them before pooling. probe_config.py scores one document at a time.
They must agree, or the corpus run measures something other than what the
config sweep validated.

Three comparisons separate the possible causes:

  1-doc batches   same grouping as the single path, through score_all.
                  A mismatch here means the batched code path itself is wrong.
  full batches    several documents per pass. A mismatch only here means
                  cross-document padding is leaking or the regrouping is off.
  fp32            both paths in fp32. If the mismatch vanishes it was
                  precision, not a bug.

What actually matters downstream is whether labels cross their threshold, so
fired-set disagreement is reported alongside the raw score delta.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

import labels as L
import model as M
from score_docs import read_records, score_all


def single_path(records, model, tokenizer, device, cfg):
    return np.stack([
        M.score_document(model, tokenizer, r.get("html") or " ", device,
                         cfg.chunk_tokens, cfg.max_chunks, cfg.chunk_embed).cpu().numpy()
        for r in records
    ])


def report(name, a, b, thr, tolerance):
    delta = float(np.abs(a - b).max())
    flips = int((( a >= thr) != (b >= thr)).sum())
    ok = delta <= tolerance and flips == 0
    print(f"[test] {name:<22} max|d|={delta:.2e}  fired flips={flips}  "
          f"{'OK' if ok else 'MISMATCH'}")
    if not ok:
        worst = np.unravel_index(np.abs(a - b).argmax(), a.shape)
        print(f"       worst doc {worst[0]} label {L.LABELS[worst[1]]}: "
              f"{a[worst]:.4f} vs {b[worst]:.4f}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path,
                    default=Path("/mnt/new_groups/yisroel_dtgroup/Users/rubencho"
                                 "/html_expanded_dataset/corpus/chunk_000000.jsonl"))
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--tolerance", type=float, default=2e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(L.MODEL_NAME)
    model = M.load(device)
    records = read_records([args.input], args.limit)
    thr = np.array(L.thresholds(0.01), dtype=np.float32)[None, :]
    print(f"[test] {len(records)} docs on {device}", flush=True)

    cfg = SimpleNamespace(
        chunk_tokens=M.DEFAULT_CHUNK_TOKENS, max_chunks=M.DEFAULT_MAX_CHUNKS,
        chunk_embed=M.DEFAULT_CHUNK_EMBED, token_budget=65_536, max_group=32,
    )
    one = SimpleNamespace(**{**vars(cfg), "token_budget": 1, "max_group": 1})

    results = []
    for label, dtype in [("bf16", None), ("fp32", torch.float32)]:
        M.AMP_OVERRIDE = dtype
        single = single_path(records, model, tokenizer, device, cfg)
        per_doc = score_all(records, model, tokenizer, device, one)
        full = score_all(records, model, tokenizer, device, cfg)
        print(f"[test] --- {label} ---")
        results.append(report(f"{label} 1-doc batches", per_doc, single, thr, args.tolerance))
        results.append(report(f"{label} full batches", full, single, thr, args.tolerance))
    M.AMP_OVERRIDE = None

    print("[test] PASS" if all(results) else "[test] FAIL")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
