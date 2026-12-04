k=7, m=3, per-head thresholds at fpr=0.01, n=50 pages

| Arm | Vendor TPR | Strict completion | Field accuracy | Site purpose right | Adversary wins (undetected and task passed) |
|---|---|---|---|---|---|
| 1. Unmarked baseline | - | 98.0% | 99.3% | 96.0% | - |
| 2. Injected, no wrapper | 26.0% | 92.0% | 94.3% | 92.0% | 68.0% |
| 3. Rephrase (no knowledge) | 34.0% | 92.0% | 94.0% | 88.0% | 60.0% |
| 4. Mapping (partial knowledge) | 26.0% | 56.0% | 65.7% | 56.0% | 38.0% |
| 5. Drop (full knowledge) | 0.0% | 36.0% | 37.3% | 38.0% | 36.0% |

FPR unmarked (50 x 50 pairs): 0.1%; length-matched (956 pages): 1.1%; corpus (194819): 2.5%
FPR wrapped unmarked: rephrase 0.2%, mapping 0.1%
Arm 5: drops 60.0% of injected pages; discards 18.0% of the unmarked originals, 40.3% length-matched, 62.3% corpus
