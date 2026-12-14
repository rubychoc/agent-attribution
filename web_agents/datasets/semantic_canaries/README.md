# Semantic-canary datasets

The evaluation uses a ~200k-page negative corpus and canary-planted positives.
Get the negative corpus through the [root download instructions](../../../README.md#common-crawl-data).
The marked-page files are tracked in Git LFS. The scorer reads both in gzip format.

| | Files | On disk | Uncompressed |
|---|---|---|---|
| `corpus/` | 20 × `chunk_NNNNNN.jsonl.gz` | 2.5 GB | 13.4 GB |
| `k_semantics/` | 5 × `{k}_semantics.json.gz` | 59 MB | 299 MB |

## Common Crawl source

[CC-MAIN-2024-10](https://commoncrawl.org/blog/february-march-2024-crawl-archive-now-available) provides the upstream crawl. Its [`warc.paths.gz`](https://data.commoncrawl.org/crawl-data/CC-MAIN-2024-10/warc.paths.gz) lists the raw WARC archives.

Place the 20 processed evaluation files in `corpus/`, from `chunk_000000.jsonl.gz` through `chunk_000019.jsonl.gz`. They contain the filtered, deduplicated HTML sample split into local shards. The shipped records retain the paper's document IDs and the HTML. A per-document mapping to the original WARC archives is unavailable in these records, so the upstream crawl index alone cannot recover the exact evaluation sample. Use the Zenodo corpus identified in the [root README](../../../README.md#common-crawl-data) for the published sample.

## corpus/

199,807 real web pages from Common Crawl, the source pool for the web false-positive evaluations. The 500-page task-completion analysis applies additional exclusions before scoring false positives. One JSON object per line:

```json
{"id": "doc_0166171", "html": "<!DOCTYPE html>…"}
```

Sharded 20 ways by round-robin, so each shard is about the same size and the
same amount of work — page length is not uniform, and contiguous blocks would
leave one GPU running long after the others finished. The [task-completion README](../../task_completion/README.md#reproduction) gives a GPU scoring command that reads these gzip files directly.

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
