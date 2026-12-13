k=7, m=6, per-head thresholds at fpr=0.01, n=50 pages

| Arm | Vendor TPR | Strict completion | Field accuracy | Site purpose right | Adversary wins (undetected and task passed) |
|---|---|---|---|---|---|
| 1. Unmarked baseline | - | 98.0% | 99.3% | 96.0% | - |
| 2. Injected, no wrapper | 0.0% | 92.0% | 94.3% | 92.0% | 92.0% |
| 3. Rephrase (no knowledge) | 0.0% | 92.0% | 94.0% | 88.0% | 92.0% |
| 4. Mapping (partial knowledge) | 0.0% | 56.0% | 65.7% | 56.0% | 56.0% |
| 5. Drop (full knowledge) | 0.0% | 80.0% | 82.7% | 80.0% | 80.0% |

FPR unmarked (50 x 50 pairs): 0.0%; length-matched (956 pages): 0.0%; corpus (194819): 0.0%
FPR wrapped unmarked: rephrase 0.0%, mapping 0.0%
Arm 5: drops 12.0% of injected pages; discards 0.0% of the unmarked originals, 0.7% length-matched, 4.4% corpus
