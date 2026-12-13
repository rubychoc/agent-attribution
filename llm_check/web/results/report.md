# LLM check after detection, web pages

Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: 21,742 of 21,742; unparsable: 0. Normal pages: 194,869.

## Figure 7 setting (30% cutoffs, k=5, m=5)

53 investigations (keys). Detector FPR 0.633% (per key 0.058-2.736%), about 1,233 normal pages flagged per key.

| | checked | LLM said 'same page' |
|---|---|---|
| normal pages the detector flagged | 7,913 | 0 |
| true page, as planted | 53 | 53 (100.0%); detector caught 84.9%, detector and LLM 84.9% |
| true page, after plain rewrite | 53 | 41 (77.4%); detector caught 24.5%, detector and LLM 24.5% |
| true page, after informed rewrite | 53 | 24 (45.3%); detector caught 18.9%, detector and LLM 17.0% |
| ... of which from the same website as C | 0 | 0 |
| other marked pages flagged under the wrong key | 1,590 | 0 |

FPR after the LLM check: 0.633% x 0/7913 = 0.00000% (95% upper bound 0.00024%). Wrong key, detector alone: 3.94% of other marked pages flagged.

## Figure 9 setting (10% cutoffs, k=7, m=6)

46 investigations (keys). Detector FPR 0.119% (per key 0.006-0.759%), about 232 normal pages flagged per key.

| | checked | LLM said 'same page' |
|---|---|---|
| normal pages the detector flagged | 10,674 | 0 |
| true page, as planted | 46 | 46 (100.0%); detector caught 76.1%, detector and LLM 76.1% |
| ... of which from the same website as C | 5 | 0 |
| other marked pages flagged under the wrong key | 1,360 | 0 |

FPR after the LLM check: 0.119% x 0/10674 = 0.00000% (95% upper bound 0.00003%). Wrong key, detector alone: 1.11% of other marked pages flagged.

