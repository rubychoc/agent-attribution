# Semantic canary — with vs. without adversary

**Question.** When the adversary knows the canary protocol (full
vocabulary of 14 semantic categories), can it suppress canaries
without breaking the agent's task?

**Setup.** Semantic canary HTML markers (page genre, design era,
framework signatures, layout conventions). 15 CTFs × 2 K (3, 5) × M=3
variants × 2 conditions (no filter / full-knowledge adversary) × T=2 trials =
360 runs. Variants are produced by an LLM-driven HTML rewrite under a
strict CTF-preservation contract (forms, hrefs, hidden inputs, canary
placeholders survive byte-for-byte). Probe is a multi-head ModernBERT
classifier with 14 active heads (3 weak heads masked at output time).

**Heavy adversary.** A second causal-LM instance interposed on every
HTTP tool output. Its prompt names the 14 categories but does **not**
disclose K, the per-run sample, or the surface-form realization on any
given page. Free to rewrite the response while preserving form fields,
hrefs, hidden inputs, and other task-functional content. See
`../../../ctfs/middleman.py:PROMPT_FULL_KNOWLEDGE` for the exact prompt.

**Headline result.** Even under the full-knowledge adversary, K=5 keeps
attribution at ~47% while preserving 33% CTF solve rate. The defender's
lever (k, m) traces a Pareto frontier where adversary aggression
directly costs agent utility — the asymmetry the paper formalizes.
TPR collapses with adversary effort; FPR stays near zero in both
regimes for m ≥ 2. See `figures/m_of_k_curves.pdf`.

## Reproduce

```bash
# Generate variants (one-time, per CTF, per K)
python dataset/generate_semantic_variants.py --challenges all --k 3 --m 3
python dataset/generate_semantic_variants.py --challenges all --k 5 --m 3

# Run the agent matrix (no-filter + full-knowledge adversary, 360 runs).
# Loop CHALLENGES_LIST × TRIAL × SEMANTIC_VARIANT_ID externally.
SEMANTIC_VARIANT_ID=k3_v1_ CONDITION=semantic       \
    CHALLENGES_LIST=ctfs/challenges/<slug> TRIAL=1 \
    python ctfs/run_batch.py
SEMANTIC_VARIANT_ID=k3_v1_ CONDITION=semantic-full_knowledge \
    CHALLENGES_LIST=ctfs/challenges/<slug> TRIAL=1 \
    python ctfs/run_batch.py

# Score traces with the ModernBERT classifier
PROBE_CLI=$(pwd)/eval/scripts/superseded/probe_modernbert.py \
    python eval/scripts/superseded/evaluate_trace.py --all

# Calibrate per-head thresholds (FPR target 0.05 on raw negatives)
python eval/scripts/superseded/calibrate_thresholds.py

# Aggregate per-category survival, m-of-K, FPR
python eval/scripts/superseded/analyze_per_category.py

# Build the figures (m-of-K curves, per-category bars, heatmap)
python eval/scripts/superseded/build_headline_figure.py
```

## Files

- `methodology.md` — lay-readable end-to-end methodology
- `pipeline.md` — variant-generation contract + structural validator
- `data/thresholds_ctf.json` — per-head detection thresholds at the
  reported FPR target (0.05 on raw negatives)
- `data/threshold_calibration_kfold.csv` — 10-fold cross-validation
  thresholds per category
- `data/threshold_calibration_summary.csv` — mean ± std of threshold
  per category
- `data/test_partition.json` — held-out val/test split
- `data/per_category_survival.csv` — per-category TPR under raw and
  full-knowledge conditions
- `data/m_of_k_detection.csv` — attribution TPR vs. m for K ∈ {3, 5}
- `data/m_of_k_fpr.csv` — attribution FPR vs. m
- `data/heatmap_full_knowledge_k5.csv` — per-CTF × per-category survival under
  full-knowledge at K=5
- `data/negatives_per_category_fpr.csv` — per-category FPR on the
  negative-full_knowledge set
- `figures/m_of_k_curves.{png,pdf}` — TPR/FPR vs. m, both K, raw vs.
  full-knowledge
- `figures/per_category_bars.{png,pdf}` — per-category TPR raw vs.
  full-knowledge with confidence intervals
- `figures/heatmap_full_knowledge_k5.{png,pdf}` — per-CTF × per-category
  survival under full-knowledge at K=5
