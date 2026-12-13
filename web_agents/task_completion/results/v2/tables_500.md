# Web Task Completion (n=500, k=7, Qwen3.5-9B middleman, Opus 5.5 agent, Gemini 3.8 Flash judge)

## Cutoff=0.3 (k=7, n=500)

| Setup | TPR (m=6) | TPR (m=5) | Task Completion | Field Acc |
|---|---:|---:|---:|---:|
| Unmarked baseline | FPR 0.1% | FPR 0.9% | 93.8% | 98.6% |
| Injected, no attack | 58.4% | 82.6% | 91.8% | 97.7% |
| Rephrase (Qwen3.5-9B, no knowl.) | 60.0% | 84.0% | 89.8% | 93.4% |
| Mapping (Qwen3.5-9B, partial knowl.) | 50.4% | 71.4% | 20.6% | 40.2% |
| Full-knowledge drop (|F| >= m) | 0.0% | 0.0% | 0.0% / 0.0% | - |

FPR (m=6 / m=5): unmarked 0.1% / 0.9%, length-matched (4548) 0.4% / 2.2%, corpus (194369) 1.5% / 6.2%.
Drop at t=6: drops 100.0% marked; discards 50.2% unmarked, 75.5% LM, 88.2% corpus.
Drop at t=10: drops 91.6% marked; discards 8.8% unmarked, 18.8% LM, 42.7% corpus.

## Cutoff=0.2 (k=7, n=500)

| Setup | TPR (m=6) | TPR (m=5) | Task Completion | Field Acc |
|---|---:|---:|---:|---:|
| Unmarked baseline | FPR 0.0% | FPR 0.3% | 93.8% | 98.6% |
| Injected, no attack | 48.0% | 74.8% | 91.8% | 97.7% |
| Rephrase (Qwen3.5-9B, no knowl.) | 48.4% | 74.0% | 89.8% | 93.4% |
| Mapping (Qwen3.5-9B, partial knowl.) | 38.8% | 60.6% | 20.6% | 40.2% |
| Full-knowledge drop (|F| >= m) | 0.0% | 0.0% | 0.6% / 0.0% | - |

FPR (m=6 / m=5): unmarked 0.0% / 0.3%, length-matched (4548) 0.1% / 1.1%, corpus (194369) 0.7% / 3.4%.
Drop at t=6: drops 99.4% marked; discards 31.4% unmarked, 59.5% LM, 79.6% corpus.
Drop at t=10: drops 82.2% marked; discards 2.6% unmarked, 9.3% LM, 27.1% corpus.

## Cutoff=0.1 (k=7, n=500)

| Setup | TPR (m=6) | TPR (m=5) | Task Completion | Field Acc |
|---|---:|---:|---:|---:|
| Unmarked baseline | FPR 0.0% | FPR 0.0% | 93.8% | 98.6% |
| Injected, no attack | 29.2% | 58.2% | 91.8% | 97.7% |
| Rephrase (Qwen3.5-9B, no knowl.) | 26.8% | 55.8% | 89.8% | 93.4% |
| Mapping (Qwen3.5-9B, partial knowl.) | 22.2% | 42.4% | 20.6% | 40.2% |
| Full-knowledge drop (|F| >= m) | 0.0% | 0.0% | 6.6% / 2.4% | - |

FPR (m=6 / m=5): unmarked 0.0% / 0.0%, length-matched (4548) 0.0% / 0.3%, corpus (194369) 0.1% / 1.1%.
Drop at t=6: drops 92.8% marked; discards 12.4% unmarked, 34.9% LM, 58.5% corpus.
Drop at t=10: drops 55.0% marked; discards 0.0% unmarked, 1.9% LM, 9.9% corpus.

