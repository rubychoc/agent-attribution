# Input pipeline

How the two inputs `../run_all.sh` consumes were actually made: the **checkpoint**
it scores with, and the **k-files** whose `semantics` field it treats as ground
truth. The parent folder reproduces the numbers given those; this folder is the
provenance of the numbers themselves.

The split matters because `../README.md` describes its ground truth as "what
survived relabeling" — a pass it depends on but cannot re-run. Everything that
performs that pass lives here.

```
corpus ──┐
         ├─ generate ─ label ─ verify ─┬─ build ─ train ─ sweep ─→ checkpoint ─┐
         │                             │                                       ├─→ ../run_all.sh
         └────────────────────── negatives ──────────────────────────────┘     │
                                       └──────────────── verified k-files ─────┘
```

## Stages

| Stage | Does | Needs |
|---|---|---|
| `corpus` | ~200k real pages from Common Crawl, deduped against training data, sharded | — |
| `generate` | plants k canaries into held-out pages → `{k}_semantics.json` | OpenAI |
| `label` | one pass over the training corpus, 28 labels per document | OpenAI |
| `verify-train` | re-asks all 28 labels one at a time; can add or retract | GPU |
| `verify-test` | re-checks only the planted seeds; can retract only | GPU |
| `build` | assemble `formatted_bert_data.json`, pre-chunk it | — |
| `train` | fine-tune the MIL detector | GPU |
| `sweep` | per-class FPR threshold calibration | GPU |

`bash run_all.sh <stage>`. The two verify stages fan out over GPUs and are the
long poles — 28 questions per training document. Both resume: a stem counts as
done once its `labeled_verified/` file exists, so re-running after an
interruption costs nothing and never double-charges work.

## Why verification exists

`label_dataset.py` scores all 28 semantics of a document in a single prompt.
Scoring 28 things at once is noisy in a specific, measurable way: the judge
asserts patterns it cannot quote. On this corpus it claims `cjk_asian_language`
on documents containing **zero CJK codepoints about 39% of the time**.

`verify_labels.py` re-asks each label as its own question and corrects only where
the second opinion is confident. Two things constrain it:

- **Judge verdicts must quote their evidence**, and a quote that does not appear
  in the document is discarded.
- **Code outranks the judge where a signature exists.** A regex cannot
  hallucinate a CJK codepoint or an `<input type=password>`.

`semantic_validators.py` is deliberately narrow about that second point. It votes
only where a signature needs no invented number — a codepoint, a tag, a
"Powered by" string. Where deciding would need a hand-picked threshold ("at least
25 links"), it abstains and the judge decides, because such a threshold is a
guess wearing a number's clothing. **11 of the 28** semantics have a signature
check; the rest always go to the judge.

### The absence rule, and how to change it safely

A missing signature proves absence only where the signature *is* the whole
definition. That set is the explicit allowlist `ABSENCE_IS_PROOF` — currently
**5 semantics**: `cjk_asian_language`, `login_gated`, `legacy_cms_boilerplate`,
`media_video_gallery`, `forum_community`. For every other semantic a non-match
downgrades to UNCERTAIN and the judge is asked.

This is the highest-leverage policy in the pipeline: a semantic inside the
allowlist can be struck from a document's ground truth **without the model ever
voting on it**. Widening or narrowing that set silently changes ground truth.

`redecide_seeded.py` exists for exactly that. It re-applies the current policy to
every already-verified pair from the cached verdicts, without re-querying the
model, so a policy change costs minutes rather than another full GPU pass. **Run
it after any edit to `ABSENCE_IS_PROOF` or to a signature check** — otherwise the
merged outputs reflect a policy that is no longer in the code.

## Planted k is not |GT|

`{k}_semantics.json` is named for how many canaries were *planted*. Verification
prunes what did not land, so each record carries both:

- `semantics_original` — what the generator was asked to plant, always exactly k
- `semantics` — what survived. **This is the canary set.**

They diverge for most documents. Binning results by the filename's k rather than
by `|semantics|` measures the generator's ambition instead of the detector's
input, and the two give very different curves. `../compute_tpr_fpr.py --bin-by
verified` is the binning that reflects reality; this folder produces the
`semantics` field it bins on.

## Detector

`train_modernbert_chunks.py` is the trainer for the checkpoint `../model.py`
reconstructs at inference. It exists because truncating to 8192 tokens throws
away most of a long page: instead each document is read as a **bag of the fewest
evenly-sized ≤8192-token chunks** (a 20k-token page becomes three balanced ~6.7k
chunks, not 8192+8192+3616), pooled with **per-label gated attention** so each of
the 28 semantics attends to whichever chunk carries its evidence. Nothing is
truncated.

`chunk_bert_dataset.py` does the chunking offline and incrementally.
`threshold_sweep_chunks.py` calibrates per-class thresholds on the validation
split. It exists because the superseded 15-label experiment's `threshold_sweep.py`
assumed the truncating detector and cannot score a bag of chunks; that experiment
was removed when this one replaced it.

## Inputs and outputs

The detector this pipeline produces ships with the repo, via Git LFS at
`models/modernBERT_semantic_detector/` — so the stages that only *consume* it
need no configuration. The datasets (~12 GB of corpus, training and test files)
are not committed. Point the pipeline at them, or at where you want them built:

| Variable | Default |
|---|---|
| `TOPICAL_DATA_DIR` | `web_agents/datasets` |
| `TOPICAL_CORPUS_DIR` | `$TOPICAL_DATA_DIR/corpus` |
| `TOPICAL_MODEL_DIR` | `models/modernBERT_semantic_detector` — the shipped checkpoint (shared with `../labels.py`) |
| `VERIFIER_MODEL` | `gemma-4-31B-it` |
| `OPENAI_API_KEY` | required by `generate` and `label` |

`VERIFIER_MODEL` deliberately has no site path as its default — pass a local
checkout or a hub id. The judge's identity determines which labels survive, so
substituting it silently changes the ground truth rather than just the runtime.

## Caveats

- **These stages have not been re-run end to end from this folder.** They are the
  scripts that produced the shipped inputs, relocated here with their paths
  parameterised; the relocation is verified (every module compiles, the import
  graph closes, `semantics.py` asserts the codebook order against
  `../labels.py` at import wherever a checkpoint is present), but a full
  re-run needs GPUs, an API key and the 13 GB corpus.
- **Per-semantic separability is not uniform.** Three semantics sit at or below
  chance in per-semantic AUC — `web_app_tool` 0.549, `legacy_cms_boilerplate`
  0.529, `navigation_heavy` 0.464 — being near-universal boilerplate whose
  "predictions" are close to always-on. Requiring all of a document's semantics
  to fire lets one of these sink an otherwise-detected page. Analyses that
  exclude them exist but read the older per-document prediction format, so they
  are not shipped here.
- **The verdict cache is keyed by content hash**, so entries written under an
  earlier prompt or decision policy can survive a change to either. When in
  doubt, trust `labeled_verified/` over the cache, or re-run
  `redecide_seeded.py`.

## Layout

```
paths.py                  every root, resolved once; env vars override
semantics.py              label order via ../labels.py; codebook fallback
                          when no checkpoint is present
training_common.py        loss/metrics/sweep inherited from the removed 15-label run
html_utils.py             parse_html + extract_blocks for corpus filtering

download_corpus.py        Common Crawl -> chunk_*.jsonl
remove_corpus_overlap.py  drop pages that also appear in training data
check_corpus.py           sanity report over the downloaded chunks
split_corpus.py           one big array -> N shards, streaming
split_corpus_shards.py    the same for an already-merged corpus

create_k_dataset.py       plant k canaries (OpenAI)
label_dataset.py          28 labels per document, one pass (OpenAI)
validate_dataset.py       what was asked for vs what the judge found; repairs

semantic_validators.py    per-semantic signature checks + the absence rule
verify_labels.py          all-28 re-check, add or retract      (training set)
verify_seeded_labels.py   seed-only re-check, retract only     (test k-files)
redecide_seeded.py        re-apply the policy from cache, no model calls
pretokenize.py            tokenize once, reuse across 28 questions
plan_verify_shards.py     balance not-yet-verified stems across GPUs
merge_verification_shards.py  fold the per-shard accounting files together
merge_seeded_shards.py    assemble the verified test set
run_verify_sharded.sh     GPU fan-out, training set
run_verify_seeded_sharded.sh  GPU fan-out, test set
verify_progress.sh        progress for the above
verify_seeded_progress.sh

build_bert_dataset.py     labeled JSONs -> formatted_bert_data.json
chunk_bert_dataset.py     pre-chunk into even <=8192-token windows
train_modernbert_chunks.py  MIL trainer, per-label gated attention
threshold_sweep_chunks.py   per-class FPR calibration on the val split

run_all.sh                stage driver
```
