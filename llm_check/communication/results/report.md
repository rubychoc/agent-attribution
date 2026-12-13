# LLM check after detection: 180,000 conversations, 30 semantics, k=9, 10% cutoffs

Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: 489,349; unparsable: 5. Flagged sets taken at m = 5 (smallest m with detector FPR <= 1%).

## No rewording

True sessions judged: 180,000 of 180,000. Innocent flagged chats judged: 63,345 (from 100 planted chunks). Look-alikes judged: 1,461.

| m | detector FPR | innocent flagged, checked | LLM said 'contains C' (false hits) | FPR after the check (95% upper bound) | TPR detector | TPR detector + LLM |
|---|---|---|---|---|---|---|
| 5 | 0.332% | 63,345 | 0 | 0.00000% (< 0.00002%) | 51.4% | 51.4% |
| 6 | 0.050% | 9,604 | 0 | 0.00000% (< 0.00002%) | 27.1% | 27.1% |
| 7 | 0.005% | 1,007 | 0 | 0.00000% (< 0.00002%) | 9.9% | 9.9% |
| 8 | 0.000% | 69 | 0 | 0.00000% (< 0.00002%) | 2.3% | 2.3% |
| 9 | 0.000% | 0 | 0 | nan% (< nan%) | 0.2% | 0.2% |

LLM finds C in its own true session (regardless of the detector): 100.00%. Look-alike false hits: 0 / 1,461.

## Rewording attack

True sessions judged: 180,000 of 180,000. Innocent flagged chats judged: 63,054 (from 100 planted chunks). Look-alikes judged: 1,489.

| m | detector FPR | innocent flagged, checked | LLM said 'contains C' (false hits) | FPR after the check (95% upper bound) | TPR detector | TPR detector + LLM |
|---|---|---|---|---|---|---|
| 5 | 0.332% | 63,054 | 2 | 0.00001% (< 0.00003%) | 22.0% | 22.0% |
| 6 | 0.050% | 9,480 | 1 | 0.00001% (< 0.00002%) | 8.4% | 8.4% |
| 7 | 0.005% | 946 | 0 | 0.00000% (< 0.00002%) | 2.1% | 2.1% |
| 8 | 0.000% | 40 | 0 | 0.00000% (< 0.00003%) | 0.3% | 0.3% |
| 9 | 0.000% | 2 | 0 | 0.00000% (< 0.00002%) | 0.0% | 0.0% |

LLM finds C in its own true session (regardless of the detector): 100.00%. Look-alike false hits: 0 / 1,489.

