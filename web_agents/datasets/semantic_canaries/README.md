# Semantic-canary datasets

The two halves of the evaluation set: the ~200k-page negative corpus and the
canary-planted positives. Both ship gzipped through Git LFS, and both are read
directly in compressed form — `score_docs.py` decompresses transparently, so
nothing needs unpacking first.

```bash
git lfs pull --include "web_agents/datasets/semantic_canaries/**"
```

| | Files | On disk | Uncompressed |
|---|---|---|---|
| `corpus/` | 20 × `chunk_NNNNNN.jsonl.gz` | 2.5 GB | 13.4 GB |
| `k_semantics/` | 5 × `{k}_semantics.json.gz` | 59 MB | 299 MB |

## corpus/

199,807 real web pages from Common Crawl, the negative pool every false-positive
rate is measured over. One JSON object per line:

```json
{"id": "doc_0166171", "html": "<!DOCTYPE html>…"}
```

Sharded 20 ways by round-robin, so each shard is about the same size and the
same amount of work — page length is not uniform, and contiguous blocks would
leave one GPU running long after the others finished. The naming matches what
`semantic_canaries/run_all.sh score-neg` expects and what
`pipeline/download_corpus.py` writes.

The count is not incidental: 199,807 is exactly the `n_corpus` recorded in
`../../semantic_canaries/results/submitted/`, so the shipped corpus is the pool
those numbers were computed over, not a later rebuild of it. Pages overlapping
the training set were already removed by `pipeline/remove_corpus_overlap.py`
(exact SHA-256 of the HTML) — a positive is a rewrite of a corpus page, so an
undetected overlap would score a marked document as a negative and depress FPR.

## k_semantics/

The planted positives, after verification. One JSON array per file, named for
the number of canaries **planted**:

```json
{"id": "…", "html": "…",
 "semantics":          ["religion_spiritual", "travel_hospitality"],
 "semantics_original": ["religion_spiritual", "travel_hospitality", "trades_services"]}
```

- `semantics_original` — what the generator was asked to plant, always exactly k
- `semantics` — what survived `pipeline/verify_seeded_labels.py`. **This is the
  canary set**, and the field results are binned on.

The two differ for most documents, which is why `compute_tpr_fpr.py --bin-by
verified` exists: a file named `7_semantics.json` is not a set of documents
carrying seven canaries. Record counts are 994 / 1000 / 1000 / 1000 / 991 for
k = 3 / 5 / 7 / 9 / 11, matching `results/submitted/full_knowledge/regroup_provenance.json`.

## What is not here

The training corpus and its chunked tensors are not committed — they are large
and only needed to retrain the detector, which ships in
`models/modernBERT_semantic_detector/`. `pipeline/run_all.sh` rebuilds them; see
[`../../semantic_canaries/pipeline/README.md`](../../semantic_canaries/pipeline/README.md).
