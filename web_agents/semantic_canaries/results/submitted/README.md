# Submitted operating point

The document-level rate summaries behind the two web panels in the paper.
`eval/scripts/make_paper_figures.py` redraws those panels from these files, so
the figures cannot drift from the numbers they claim to show.

These are kept apart from `../verified/` because they are a different operating
point, not a different rendering of the same one:

| | `submitted/` | `../verified/` |
|---|---|---|
| per-class FPR target | 0.10 full-knowledge, 0.30 rephrase | 0.01 |
| canary library | 25 labels (three dropped, below) | all 28 |
| binning | verified \|GT\| | verified \|GT\| |
| written by | the rate scripts that produced the paper | `compute_tpr_fpr.py` |

Averaging or substituting one for the other would mix thresholds, so each has
its own directory and the figure script takes `--source`.

## The three dropped semantics

`web_app_tool` (AUC 0.549), `legacy_cms_boilerplate` (0.529) and
`navigation_heavy` (0.464) are near-universal boilerplate the detector cannot
separate — at or below chance. Because a document is flagged only when *m* of
its canaries fire, leaving them in let a semantic the detector cannot see sink
an otherwise-detected page. Removing them raises clean TPR at m=5 from 0.624 to
0.847.

`drop_semantics_provenance.json` in each subdirectory records exactly which
labels and documents the removal touched; `full_knowledge/regroup_provenance.json`
records the earlier regrouping from planted k to verified |GT|, including how
many documents each group drew from each source file.

## Contents

```
full_knowledge/
  defender_doc_tpr_fpr_by_k.json   TPR + FPR under the GT-aware rule, k=1..8
  attacker_doc_tpr_fpr_by_k.json   the same, GT-blind FPR
  drop_semantics_provenance.json
  regroup_provenance.json          planted k -> verified |GT|

rephrase/
  clean.json                       no adversary
  none.json                        rephrase, no knowledge of the taxonomy
  partial.json                     rephrase, given the 28 category names
  drop_semantics_provenance.json
```

In the full-knowledge pair the two sides differ in FPR only, so their TPR
columns are identical and the figure draws one TPR curve; the script asserts
this rather than assuming it. The three rephrase runs share one negative pool —
only positives are rewritten — so their FPR columns agree to within 2.9e-05 and
the figure draws one FPR line, printing the measured spread so the claim stays
checkable.

The k in a filename or key is the **verified** canary count, not the planted
one. The panels use k=7 (full knowledge) and k=5 (rephrase).
