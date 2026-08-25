# Topical CTF experiment — operating point

## Chosen: per-label FPR target τ = 0.20

Each head's threshold is the `1-τ` quantile of its scores over 150 calibration
negatives (`eval/ctf_thresholds_t02.json`); the other 150 are held out.

**Results live in `topical_ctf_t02_holdout/`, not here.** This directory measures
FPR over all 300 negatives, including the 150 that set the thresholds. The
holdout directory restricts to the held-out half, which is the honest number and
the one the paper reports. The difference is under 0.6 points at every cell, but
there is no reason to take the flattering version.

## Correction to the earlier version of this file

The first version of this note concluded that τ=0.20 served the attacker-asymmetry
claim and destroyed the knowledge-escalation claim, so the two claims needed
different operating points. **That was an artifact of evaluating at m=3.** At
m=3 with k=7 every arm is saturated, so of course they converge. The paper's
operating point is m=5, where the arms are clearly separated (clean 1.000,
no-knowledge 0.969, mapping 0.844) and the attacker ratio is at its maximum.
τ=0.20 serves both claims. One operating point, not two.

## Sweep at the operating cell (k=7, m=5, held-out negatives)

    τ     heads   clean TPR  FPR_vendor  FPR_attacker  ratio   no-know  mapping
    0.01    0.6     0.719      0.0013       0.027      21.3x    0.500    0.281
    0.02    1.2     0.844      0.0067       0.047       7.0x    0.688    0.375
    0.05    2.0     0.906      0.0142       0.047       3.3x    0.750    0.375
    0.10    3.3     1.000      0.0187       0.240      12.8x    0.906    0.562
    0.15    4.7     1.000      0.0312       0.447      14.3x    0.969    0.719
    0.20    6.3     1.000      0.0379       0.627      16.5x    0.969    0.844
    0.30    9.2     1.000      0.0904       0.867       9.6x    0.969    0.844
    0.40   11.9     1.000      0.2037       0.887       4.4x    0.969    0.938

"heads" is the mean number of the 28 firing on an unmarked session. Recovery
saturates from τ=0.10; past τ=0.20 the vendor's own FPR triples by τ=0.40 for a
single point of clean recovery. τ=0.20 is the last row before that turn.

The web operating point (τ=0.01) does not transfer: an unmarked challenge
session fires 0.63 of 28 heads there, because a hand-written template gives the
detector far less to read than a crawled page.

## Caveats that travel with these numbers

- **Selection.** The thresholds come from a held-out split, but the *choice* of
  τ was made after seeing this sweep. The paper prints the sweep, not just the
  chosen row.
- **Negative pool is 150 held-out sessions.** Vendor FPR below ~0.007 is at the
  resolution floor.
- **CTF coverage differs by k.** 11 of 15 challenges reach k=3, 7 reach k=7, so
  cross-k comparison is not apples-to-apples. Stated in the paper.
- **Positives are rewritten, negatives are not.** Marked index responses run
  ~2500 chars against ~480 unmarked, so some separation may be page size rather
  than topic. A null-rewrite control would settle it; not run. Stated in the paper.
- **No wrapper-rewritten negatives.** The per-property adversarial ROC scores
  rewritten positives against un-rewritten negatives, so it measures whether the
  rewrite pushes marked sessions down, not whether it pushes unmarked ones up.

## Reproducing

```bash
python eval/scripts/topical/topical_tpr_fpr.py \
    --runs eval/topical_runs_t02.json --negatives eval/topical_negatives_t02.json \
    --holdout eval/ctf_holdout.json --out-dir eval/experiments/topical_ctf_t02_holdout

python eval/scripts/topical/analyze_t02_properties.py \
    --runs eval/topical_runs_t02.json --negatives eval/topical_negatives_t02.json \
    --holdout eval/ctf_holdout.json --thresholds eval/ctf_thresholds_t02.json \
    --adversary semantic-partial_knowledge \
    --out  eval/experiments/topical_ctf_t02_holdout/per_property_partial.json \
    --plot eval/experiments/topical_ctf_t02_holdout/figures/eyal_ctf_roc

python eval/scripts/topical/plot_topical_ctf.py \
    --results eval/experiments/topical_ctf_t02_holdout \
    --out eval/experiments/topical_ctf_t02_holdout/figures --paper-k 7 5

python eval/scripts/topical/check_paper_claims_t02.py     # 81 claims, must print 0 disagree
```
