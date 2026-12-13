# Semantic canaries

Web-agent attribution against a **28-label topical taxonomy** (`news_editorial`,
`ecommerce_catalog`, `gambling_casino`, …), evaluated over ~200k real web pages.

This replaces an earlier 15-label design-pattern taxonomy (`ad_saturated`,
`shopify_themed`, …) scored against an 8k-document negative pool. That
experiment produced the originally submitted numbers and was removed once this
one superseded it; `git show 07408f4` recovers it. Two of its results did not
survive the change and are the reason for it: its FPR curve reported the
attacker rule for both parties (see below), and it binned documents by how many
canaries were *planted* rather than how many survived relabeling.

`pipeline/` holds everything upstream of the scoring code here — corpus
construction, canary generation, labelling, label verification, training and
calibration. It is how the checkpoint and the k-files were made.

## The three adversaries

| Condition | What it does |
|---|---|
| `clean` | no adversary; the marked page as served |
| `none` | rephrase proxy with **no knowledge** of the taxonomy |
| `partial` | same proxy, plus the 28 category names and an instruction to swap any category the page exhibits for a different one |
| full knowledge | not a rewrite. The adversary runs the **same detector** as the defender, but cannot condition on the secret canary set |

The first three are conditions on the documents; the fourth is a second
decision rule evaluated over the same scores, so it appears as extra curves on
every figure rather than as its own run.

## Defender vs full-knowledge attacker

Both parties run the same detector. They differ only in what they can count:

```
defender   knows its canary set G, flags a document when |fired ∩ G| >= m
attacker   does not know G, so it can only flag when |fired| >= m
```

`fired ∩ G` is a subset of `fired`, so the attacker flags a superset of what
the defender flags. It never misses a marked document the defender catches, and
it pays for that on every semantically rich page in the corpus. The gap is
entirely in FPR, and that is the claim the figure makes.

`FPR_defender` scores every negative against every positive's G and averages,
which is the honest "how often does an unrelated page look like *this specific*
canary" rate. The originally submitted figure never computed it — the removed
experiment's `compute_doc_tpr_fpr.py:58` (`git show 07408f4`) counts
`len(predicted_semantics) >= m` on negatives, which is the attacker rule. The new figure splits that one curve into the two
it should have been.

## Detector

`best_model.pt` (28 heads) is ModernBERT-base plus **per-label gated attention
MIL pooling** over document chunks, reconstructed in `model.py` from the
checkpoint's parameter shapes:

```
pool.V  Linear(768, 128)  \  a = w( tanh(V h) * sigmoid(U h) )   over chunks
pool.U  Linear(768, 128)  /  alpha = softmax(a, dim=chunks)      per label
pool.w  Linear(128, 28)      z_j = sum_i alpha[i,j] h_i
heads.j Linear(768,256) -> ReLU -> Dropout -> Linear(256,1)
```

The configuration was first reverse-engineered from the weights, then confirmed
against the training code that produced the checkpoint — now in `pipeline/`
(`train_modernbert_chunks.py`, `chunk_bert_dataset.py`):

- **Label order** comes from `semantic_canaries_topical.json` key order. It
  matches the order recovered from `threshold_sweep.json` and
  `training_metrics.jsonl` exactly. `labels.py` re-asserts it at import.
- **Chunk vector is CLS** (`last_hidden_state[:, 0, :]`), chunk cap 6 in
  training (his evaluator defaults to 4), 8192-token windows, raw HTML.
- **Chunks are the fewest evenly-sized windows**, not overflow windows: a
  20k-token document becomes three balanced ~6.7k chunks, not 8192 + 8192 +
  3616. `model.chunk_evenly` is his function verbatim.
- **Special tokens are added once to the whole document, then sliced**, so only
  the first chunk opens with `[CLS]` and only the last closes with `[SEP]`.
  Re-adding them per chunk feeds the pool something the model never saw.

`test_matches_reference.py` checks our scorer against his evaluator on a mixed
sample of corpus and marked documents. Current status: max abs diff 0.00029
(his JSON rounds to 4 dp), zero fired-label flips, all fired sets identical.
Re-run it after touching `model.py`.

Per-label recall of the `semantics` labels at fpr=0.01 comes out around 0.57,
below the ~0.9 the threshold sweep reports on its validation split. Since the
inference path now matches his reference exactly, this is a distribution gap
rather than a configuration bug: the sweep measures naturally-topical corpus
pages, while these are LLM-injected canaries scored against an independent
relabeling pass. It is why defender TPR sits below the old 15-label
experiment's near-1.0 — those numbers were partly circular, scoring against
the labels the generator was told to inject.

`score_docs.py` runs **one document per backbone pass**. This is not a
performance default: `test_score_paths.py` shows ModernBERT's padding mask is
not perfectly neutral, so packing chunks from different documents into one pass
shifts scores by up to 0.03 and flips labels near threshold. At one document
per pass the batched path is bit-identical to the single-document path the
config sweep validated, and it happens to be marginally faster anyway
(2.6 vs 2.4 doc/s on an RTX 6000 Ada).

## Ground truth

Each record in the k-files carries `semantics_original` (what the generator was
asked to plant, always exactly k) and `semantics` (what survived the relabeling
pass in `pipeline/`, which `verify_seeded_labels.py` performs). **`semantics` is the canary set.** They differ in the large
majority of documents — at k=7 only 38 of 1000 kept all seven — so the filename's
k is not the number of canaries a document actually carries.

## Layout

```
labels.py            28-label order, threshold loading, bitmask packing
model.py             the detector: backbone + gated-attention pool + heads
score_docs.py        JSON/JSONL in -> float16 (N, 28) sigmoid scores out
merge_negatives.py   concatenate the per-shard corpus scores
paraphrase_html.py   --adversary {none,partial}
compute_tpr_fpr.py   defender/attacker m-of-k rates
plot_curves.py       four-curve figures
probe_config.py      chunking-config search (diagnostic)
test_score_paths.py  batched vs single-document scorer agreement
run_all.sh           stage driver

pipeline/            how the checkpoint and k-files were built; own README

Figures are not written here -- plot_curves.py sends them to ../eval/figures/.
```

Raw scores are stored, never thresholded output, so re-thresholding at another
FPR target is a re-run of `compute_tpr_fpr.py` alone.

## Running it

```bash
bash run_all.sh score-neg    # 10 GPU jobs over the 20 corpus shards, ~2.2h
bash run_all.sh rephrase     # both adversaries over all 5 k-files (needs OPENAI_API_KEY)
bash run_all.sh score-pos    # 5 k x {clean, none, partial}
bash run_all.sh analyze      # rates + figures, CPU only
```

The k-files, the corpus shards and the checkpoint all ship with the repo now --
see `../datasets/semantic_canaries/` and `models/modernBERT_semantic_detector/`.
Rephrased HTML and raw scores are written outside it (they are large and
regenerable); `results/` stays here, and every figure in this section goes to
`../eval/figures/`.

## Checks

`compute_tpr_fpr.py` asserts `TPR_att >= TPR_def` and `FPR_att >= FPR_def` at
every m, both guaranteed by set inclusion, so a violation means the bitmask
arithmetic is wrong. Every results JSON records `n_pos`, `n_neg_used`, and
`n_neg_dropped_overlap` — positives are rewrites of corpus documents and share
the id space, so their sources are dropped from the negative pool.
