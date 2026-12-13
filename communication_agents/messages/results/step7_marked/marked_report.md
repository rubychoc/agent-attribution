# Step 7: vendor catch rate (TPR) on marked test messages

**TPR is conditional on successful planting**: a slot counts only if Qwen confirmed every planted semantic (s7_plant.py). Kept / slots tried: eval_k9 1,312/5,200 (25% confirmed, 3,888 dropped), eval_k7 2,497/5,200 (48% confirmed, 2,703 dropped), eval_k5 3,416/5,200 (66% confirmed, 1,784 dropped).

Marked sets planted from test_marked_src (never used for training, threshold fitting or model choice): eval_k5 3,416 (lmsys 652, sharegpt 636, wildchat 2,128), eval_k7 2,497 (lmsys 435, sharegpt 482, wildchat 1,580), eval_k9 1,312 (lmsys 230, sharegpt 242, wildchat 840).
Detector step5/runs/run2/best; per-semantic thresholds from step5/thresholds.json (calib_natural, Qwen label 0, all messages).
TPR = share of marked messages with >= m of their own key K's heads firing (Wilson 95% CI). 'before planting' = the same rule, same K, on the original message the rewrite was made from. Vendor false matches and the unmarked drop rate are the step-6 numbers on 98,778 unmarked test messages (results/step6/test_unmarked_report.md). Adversary drop of marked = share of marked messages with >= m of the 30 heads firing.

## Operating point k=5, m=4

| per-semantic threshold | TPR on marked | TPR before planting (same K) | vendor false matches (unmarked) | adversary drops marked (>= 4 of 30) | adversary drops unmarked (>= 4 of 30) | criterion 1 at this level |
|---|---|---|---|---|---|---|
| 30% | 98.5% [98.0, 98.9] | 8.8% [7.9, 9.8] | 11.173% [11.059, 11.267] | 100.0% [99.9, 100.0] | 96.3% [96.2, 96.5] | n/a (false matches >= 1%) |
| 10% | 86.6% [85.4, 87.7] | 0.4% [0.2, 0.6] | 1.091% [1.071, 1.111] | 99.9% [99.7, 99.9] | 71.4% [71.1, 71.7] | n/a (false matches >= 1%) |
| 5% | 62.3% [60.7, 63.9] | 0.0% [0.0, 0.1] | 0.241% [0.236, 0.247] | 99.3% [99.0, 99.6] | 48.6% [48.2, 48.9] | fails |
| 1% | 7.5% [6.7, 8.4] | 0.0% [0.0, 0.1] | 0.009% [0.008, 0.009] | 68.4% [66.8, 70.0] | 10.0% [9.8, 10.2] | fails |

## Over all (k, m): highest TPR with vendor false matches < 1% on unmarked

| threshold | k | m | TPR on marked | vendor false matches | adversary drops unmarked | adversary drops marked |
|---|---|---|---|---|---|---|
| 30% | 9 | 9 | 87.3% [85.4, 89.0] | 0.708% | 67.2% | 99.4% [98.8, 99.7] |
| 10% | 9 | 6 | 95.2% [93.9, 96.2] | 0.980% | 44.3% | 99.2% [98.6, 99.6] |
| 5% | 9 | 5 | 91.7% [90.1, 93.1] | 0.719% | 32.8% | 99.1% [98.4, 99.5] |
| 1% | 7 | 3 | 52.6% [50.6, 54.5] | 0.665% | 22.8% | 91.8% [90.6, 92.8] |

## Threshold level 30% calib FPR

### k=5 (mean K heads firing: marked 4.88, before planting 1.61 of 5; all 30: marked 24.33, before 11.72)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.9% [99.7, 100.0] | 79.0% [77.6, 80.3] | 100.0% | 99.8% | 99.9% | 77.1% | 81.1% | 78.9% | 85.796% | 100.0% [99.9, 100.0] | 100.0% [99.8, 100.0] | 99.9% |
| 2 | 99.7% [99.5, 99.8] | 48.2% [46.5, 49.9] | 100.0% | 99.5% | 99.7% | 46.3% | 49.1% | 48.5% | 57.838% | 100.0% [99.9, 100.0] | 99.6% [99.3, 99.8] | 99.5% |
| 3 | 99.3% [98.9, 99.5] | 22.8% [21.5, 24.3] | 99.4% | 99.4% | 99.2% | 21.6% | 23.0% | 23.2% | 29.685% | 100.0% [99.9, 100.0] | 98.9% [98.4, 99.2] | 98.5% |
| 4 | 98.5% [98.0, 98.9] | 8.8% [7.9, 9.8] | 99.4% | 99.1% | 98.1% | 10.3% | 9.0% | 8.4% | 11.173% | 100.0% [99.9, 100.0] | 97.2% [96.6, 97.7] | 96.3% |
| 5 | 90.2% [89.1, 91.1] | 2.0% [1.6, 2.5] | 89.7% | 92.3% | 89.7% | 2.3% | 3.1% | 1.6% | 2.615% | 100.0% [99.9, 100.0] | 94.1% [93.3, 94.9] | 92.9% |

### k=7 (mean K heads firing: marked 6.85, before planting 2.29 of 7; all 30: marked 26.60, before 12.06)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100.0% [99.8, 100.0] | 88.7% [87.4, 89.9] | 100.0% | 100.0% | 100.0% | 90.6% | 88.6% | 88.2% | 92.233% | 100.0% [99.8, 100.0] | 100.0% [99.8, 100.0] | 99.9% |
| 2 | 99.8% [99.6, 99.9] | 65.3% [63.4, 67.2] | 99.5% | 99.8% | 99.9% | 67.4% | 66.0% | 64.6% | 73.430% | 100.0% [99.8, 100.0] | 99.9% [99.7, 100.0] | 99.5% |
| 3 | 99.7% [99.4, 99.8] | 41.2% [39.3, 43.2] | 99.5% | 99.6% | 99.7% | 43.2% | 41.9% | 40.4% | 49.301% | 100.0% [99.8, 100.0] | 99.2% [98.8, 99.5] | 98.5% |
| 4 | 99.4% [99.1, 99.7] | 20.5% [19.0, 22.2] | 99.1% | 99.6% | 99.5% | 21.1% | 21.6% | 20.1% | 27.789% | 100.0% [99.8, 100.0] | 98.0% [97.3, 98.4] | 96.3% |
| 5 | 99.0% [98.6, 99.4] | 9.1% [8.1, 10.3] | 98.9% | 99.4% | 99.0% | 8.5% | 9.8% | 9.1% | 13.025% | 100.0% [99.8, 100.0] | 95.8% [94.9, 96.5] | 92.9% |
| 6 | 97.8% [97.1, 98.3] | 3.2% [2.5, 3.9] | 97.5% | 98.8% | 97.6% | 2.3% | 3.9% | 3.2% | 4.867% | 100.0% [99.8, 100.0] | 92.6% [91.5, 93.6] | 88.2% |
| 7 | 88.9% [87.6, 90.1] | 0.6% [0.3, 0.9] | 88.5% | 88.6% | 89.1% | 0.5% | 0.8% | 0.5% | 1.222% | 100.0% [99.8, 100.0] | 88.2% [86.9, 89.4] | 82.3% |

### k=9 (mean K heads firing: marked 8.78, before planting 2.55 of 9; all 30: marked 27.21, before 10.09)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.8% [99.4, 100.0] | 90.8% [89.1, 92.2] | 100.0% | 100.0% | 99.8% | 90.0% | 90.1% | 91.2% | 95.398% | 100.0% [99.7, 100.0] | 99.8% [99.4, 100.0] | 99.9% |
| 2 | 99.6% [99.1, 99.8] | 67.6% [65.0, 70.1] | 99.1% | 100.0% | 99.6% | 69.1% | 65.3% | 67.9% | 82.815% | 100.0% [99.7, 100.0] | 99.3% [98.7, 99.6] | 99.5% |
| 3 | 99.3% [98.7, 99.6] | 44.7% [42.1, 47.4] | 99.1% | 99.6% | 99.3% | 47.4% | 45.0% | 43.9% | 63.935% | 100.0% [99.7, 100.0] | 98.2% [97.3, 98.8] | 98.5% |
| 4 | 99.2% [98.6, 99.6] | 26.7% [24.4, 29.1] | 99.1% | 99.2% | 99.3% | 30.4% | 27.7% | 25.4% | 43.697% | 100.0% [99.7, 100.0] | 94.8% [93.5, 95.9] | 96.3% |
| 5 | 99.0% [98.3, 99.4] | 13.8% [12.0, 15.8] | 98.7% | 99.2% | 99.0% | 15.2% | 15.3% | 13.0% | 26.445% | 99.9% [99.6, 100.0] | 90.1% [88.4, 91.6] | 92.9% |
| 6 | 98.6% [97.8, 99.1] | 6.4% [5.2, 7.9] | 98.7% | 99.2% | 98.5% | 6.5% | 6.6% | 6.3% | 14.157% | 99.8% [99.3, 99.9] | 83.5% [81.4, 85.4] | 88.2% |
| 7 | 97.7% [96.8, 98.4] | 3.4% [2.5, 4.5] | 98.3% | 97.9% | 97.5% | 3.5% | 5.0% | 2.9% | 6.646% | 99.6% [99.1, 99.8] | 75.8% [73.4, 78.0] | 82.3% |
| 8 | 97.0% [95.9, 97.8] | 1.1% [0.7, 1.9] | 97.4% | 96.3% | 97.0% | 1.3% | 2.1% | 0.8% | 2.611% | 99.5% [98.9, 99.7] | 67.9% [65.3, 70.4] | 75.2% |
| 9 | 87.3% [85.4, 89.0] | 0.4% [0.2, 0.9] | 87.8% | 88.0% | 86.9% | 0.4% | 0.4% | 0.4% | 0.708% | 99.4% [98.8, 99.7] | 58.1% [55.4, 60.7] | 67.2% |

### Per-semantic recall on the planted semantic, level 30% (pooled over k=5,7,9)

| semantic | n planted | head fires on rewrite | head fires on original (same messages) | calib FPR target |
|---|---|---|---|---|
| includes_justification | 1661 | 99.4% [98.9, 99.7] | 33.1% [30.9, 35.4] | 30% |
| use_of_brackets_or_placeholders | 1631 | 99.4% [98.9, 99.7] | 30.7% [28.5, 32.9] | 30% |
| uses_parenthetical_explanations | 1444 | 99.3% [98.7, 99.6] | 36.3% [33.8, 38.8] | 30% |
| uses_educational_language | 1675 | 99.2% [98.7, 99.5] | 34.1% [31.9, 36.4] | 30% |
| request_for_language_or_style | 1636 | 99.2% [98.6, 99.5] | 35.0% [32.7, 37.3] | 30% |
| uses_second_person_perspective | 1709 | 99.1% [98.6, 99.5] | 28.1% [26.1, 30.3] | 30% |
| uses_hedging_language | 1463 | 99.0% [98.4, 99.4] | 32.1% [29.7, 34.5] | 30% |
| includes_numerical_data | 1423 | 99.0% [98.4, 99.4] | 34.3% [31.9, 36.8] | 30% |
| requests_custom_format_or_template | 1632 | 99.0% [98.3, 99.3] | 30.6% [28.4, 32.9] | 30% |
| includes_contextual_background | 1562 | 98.9% [98.3, 99.3] | 32.9% [30.6, 35.3] | 30% |
| requests_confirmation_or_clarification | 1609 | 98.8% [98.2, 99.2] | 23.8% [21.8, 25.9] | 30% |
| requests_specific_perspective | 1599 | 98.8% [98.2, 99.2] | 33.5% [31.2, 35.8] | 30% |
| yes_no_question | 1569 | 98.8% [98.1, 99.2] | 25.1% [23.0, 27.3] | 30% |
| includes_self_reflection | 1676 | 98.7% [98.1, 99.2] | 31.6% [29.4, 33.9] | 30% |
| includes_constraints | 1667 | 98.7% [98.0, 99.1] | 29.5% [27.3, 31.7] | 30% |
| specifies_target_audience | 1530 | 98.5% [97.8, 99.0] | 37.3% [34.9, 39.7] | 30% |
| direct_question_formulation | 1316 | 98.5% [97.7, 99.0] | 24.9% [22.7, 27.3] | 30% |
| structured_response_format | 1566 | 98.4% [97.7, 98.9] | 31.2% [29.0, 33.6] | 30% |
| uses_directives_with_conditions | 1742 | 98.4% [97.7, 98.9] | 30.0% [27.9, 32.2] | 30% |
| includes_explicit_instructions | 1508 | 98.3% [97.6, 98.9] | 30.4% [28.2, 32.8] | 30% |
| requests_creative_or_humanlike_writing | 1542 | 97.9% [97.0, 98.5] | 32.1% [29.8, 34.5] | 30% |
| uses_emotional_language | 1696 | 97.6% [96.7, 98.2] | 32.8% [30.6, 35.1] | 30% |
| conditional_request | 1434 | 97.5% [96.5, 98.2] | 26.8% [24.6, 29.2] | 30% |
| includes_multiple_instructions | 1314 | 97.0% [96.0, 97.8] | 28.4% [26.0, 30.9] | 30% |
| uses_direct_quotes_or_excerpts | 1692 | 97.0% [96.1, 97.7] | 29.9% [27.8, 32.1] | 30% |
| requests_customization_or_personalization | 1570 | 96.6% [95.6, 97.4] | 33.9% [31.6, 36.3] | 30% |
| includes_illustrative_examples | 1691 | 93.1% [91.8, 94.2] | 31.5% [29.3, 33.7] | 30% |
| narrative_context | 1053 | 93.0% [91.3, 94.4] | 36.1% [33.2, 39.0] | 30% |
| uses_technical_language | 1313 | 90.9% [89.2, 92.3] | 32.8% [30.3, 35.4] | 30% |
| uses_field_specific_terminology | 1444 | 87.3% [85.4, 88.9] | 33.6% [31.2, 36.1] | 30% |

## Threshold level 10% calib FPR

### k=5 (mean K heads firing: marked 4.32, before planting 0.54 of 5; all 30: marked 15.69, before 5.86)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.6% [99.3, 99.8] | 40.7% [39.1, 42.4] | 99.7% | 99.4% | 99.7% | 39.1% | 41.5% | 41.0% | 61.042% | 100.0% [99.9, 100.0] | 98.9% [98.4, 99.2] | 98.5% |
| 2 | 98.9% [98.5, 99.2] | 10.9% [9.9, 12.0] | 99.2% | 99.1% | 98.7% | 9.8% | 12.3% | 10.9% | 23.759% | 100.0% [99.9, 100.0] | 93.9% [93.1, 94.7] | 93.3% |
| 3 | 96.7% [96.1, 97.3] | 2.1% [1.7, 2.6] | 97.1% | 97.5% | 96.4% | 2.5% | 2.0% | 2.0% | 6.239% | 99.9% [99.7, 100.0] | 85.2% [84.0, 86.3] | 83.8% |
| 4 | 86.6% [85.4, 87.7] | 0.4% [0.2, 0.6] | 88.8% | 87.4% | 85.7% | 0.6% | 0.3% | 0.3% | 1.091% | 99.9% [99.7, 99.9] | 73.0% [71.5, 74.5] | 71.4% |
| 5 | 50.7% [49.0, 52.3] | 0.0% [0.0, 0.2] | 47.9% | 54.1% | 50.5% | 0.0% | 0.0% | 0.0% | 0.101% | 99.8% [99.6, 99.9] | 60.4% [58.8, 62.0] | 57.4% |

### k=7 (mean K heads firing: marked 6.02, before planting 0.76 of 7; all 30: marked 18.47, before 6.01)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.8% [99.5, 99.9] | 51.4% [49.5, 53.4] | 99.5% | 100.0% | 99.8% | 50.1% | 50.0% | 52.2% | 71.909% | 100.0% [99.8, 100.0] | 99.4% [99.0, 99.6] | 98.5% |
| 2 | 99.5% [99.2, 99.7] | 18.9% [17.4, 20.5] | 99.3% | 99.6% | 99.6% | 17.5% | 19.1% | 19.2% | 36.954% | 100.0% [99.8, 100.0] | 96.0% [95.2, 96.7] | 93.3% |
| 3 | 98.9% [98.4, 99.3] | 4.7% [4.0, 5.6] | 98.6% | 99.2% | 98.9% | 4.6% | 4.6% | 4.8% | 14.448% | 100.0% [99.8, 100.0] | 90.0% [88.7, 91.1] | 83.8% |
| 4 | 97.4% [96.7, 97.9] | 0.7% [0.5, 1.1] | 97.5% | 97.1% | 97.4% | 0.7% | 0.4% | 0.8% | 4.430% | 99.9% [99.6, 100.0] | 79.2% [77.6, 80.8] | 71.4% |
| 5 | 92.2% [91.1, 93.2] | 0.1% [0.0, 0.3] | 92.9% | 93.2% | 91.7% | 0.0% | 0.2% | 0.1% | 1.051% | 99.8% [99.6, 99.9] | 66.0% [64.2, 67.9] | 57.4% |
| 6 | 75.9% [74.2, 77.6] | 0.0% [0.0, 0.2] | 76.6% | 77.0% | 75.4% | 0.0% | 0.0% | 0.0% | 0.179% | 99.7% [99.4, 99.9] | 52.3% [50.3, 54.3] | 44.3% |
| 7 | 38.5% [36.6, 40.5] | 0.0% [0.0, 0.2] | 40.0% | 39.4% | 37.8% | 0.0% | 0.0% | 0.0% | 0.018% | 99.6% [99.3, 99.8] | 37.8% [35.9, 39.7] | 32.5% |

### k=9 (mean K heads firing: marked 7.78, before planting 0.84 of 9; all 30: marked 19.71, before 4.70)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.8% [99.3, 99.9] | 54.9% [52.2, 57.6] | 100.0% | 99.6% | 99.8% | 55.2% | 55.0% | 54.8% | 79.247% | 99.9% [99.6, 100.0] | 97.2% [96.1, 97.9] | 98.5% |
| 2 | 99.3% [98.7, 99.6] | 19.7% [17.7, 22.0] | 99.1% | 99.6% | 99.3% | 22.2% | 19.4% | 19.2% | 48.379% | 99.9% [99.6, 100.0] | 90.0% [88.3, 91.5] | 93.3% |
| 3 | 98.8% [98.0, 99.2] | 6.3% [5.1, 7.8] | 98.7% | 99.2% | 98.7% | 7.8% | 7.0% | 5.7% | 23.688% | 99.8% [99.3, 99.9] | 78.0% [75.7, 80.1] | 83.8% |
| 4 | 98.5% [97.7, 99.0] | 2.6% [1.9, 3.6] | 98.7% | 98.8% | 98.3% | 3.5% | 2.9% | 2.3% | 9.679% | 99.8% [99.3, 99.9] | 63.0% [60.3, 65.5] | 71.4% |
| 5 | 97.3% [96.2, 98.0] | 0.5% [0.3, 1.1] | 98.3% | 97.5% | 96.9% | 1.3% | 0.0% | 0.5% | 3.357% | 99.4% [98.8, 99.7] | 45.2% [42.5, 47.9] | 57.4% |
| 6 | 95.2% [93.9, 96.2] | 0.2% [0.1, 0.7] | 96.5% | 94.2% | 95.1% | 0.4% | 0.0% | 0.2% | 0.980% | 99.2% [98.6, 99.6] | 32.7% [30.2, 35.3] | 44.3% |
| 7 | 89.0% [87.2, 90.6] | 0.0% [0.0, 0.3] | 91.7% | 89.3% | 88.2% | 0.0% | 0.0% | 0.0% | 0.238% | 99.1% [98.4, 99.5] | 22.9% [20.7, 25.3] | 32.5% |
| 8 | 68.8% [66.2, 71.2] | 0.0% [0.0, 0.3] | 70.9% | 67.4% | 68.6% | 0.0% | 0.0% | 0.0% | 0.045% | 98.9% [98.1, 99.3] | 15.2% [13.4, 17.3] | 23.4% |
| 9 | 31.2% [28.7, 33.7] | 0.0% [0.0, 0.3] | 31.3% | 28.5% | 31.9% | 0.0% | 0.0% | 0.0% | 0.005% | 98.7% [97.9, 99.2] | 9.8% [8.3, 11.6] | 16.3% |

### Per-semantic recall on the planted semantic, level 10% (pooled over k=5,7,9)

| semantic | n planted | head fires on rewrite | head fires on original (same messages) | calib FPR target |
|---|---|---|---|---|
| request_for_language_or_style | 1636 | 98.1% [97.3, 98.7] | 12.2% [10.7, 13.8] | 10% |
| includes_justification | 1661 | 98.0% [97.2, 98.5] | 10.5% [9.1, 12.1] | 10% |
| use_of_brackets_or_placeholders | 1631 | 97.9% [97.1, 98.5] | 10.8% [9.4, 12.4] | 10% |
| uses_educational_language | 1675 | 97.1% [96.2, 97.8] | 12.0% [10.5, 13.6] | 10% |
| yes_no_question | 1569 | 96.7% [95.8, 97.5] | 8.9% [7.6, 10.4] | 10% |
| requests_specific_perspective | 1599 | 96.3% [95.3, 97.1] | 10.4% [9.0, 12.0] | 10% |
| requests_confirmation_or_clarification | 1609 | 95.8% [94.7, 96.7] | 6.2% [5.1, 7.5] | 10% |
| includes_contextual_background | 1562 | 95.7% [94.6, 96.6] | 10.7% [9.3, 12.3] | 10% |
| requests_custom_format_or_template | 1632 | 95.6% [94.5, 96.5] | 9.2% [7.9, 10.7] | 10% |
| includes_constraints | 1667 | 94.8% [93.7, 95.8] | 9.2% [7.9, 10.7] | 10% |
| uses_hedging_language | 1463 | 94.8% [93.5, 95.8] | 10.1% [8.7, 11.8] | 10% |
| specifies_target_audience | 1530 | 94.4% [93.1, 95.4] | 11.1% [9.6, 12.8] | 10% |
| uses_second_person_perspective | 1709 | 92.9% [91.6, 94.0] | 8.1% [6.9, 9.5] | 10% |
| includes_numerical_data | 1423 | 92.1% [90.6, 93.4] | 11.5% [9.9, 13.2] | 10% |
| structured_response_format | 1566 | 91.7% [90.2, 93.0] | 10.7% [9.2, 12.3] | 10% |
| uses_parenthetical_explanations | 1444 | 90.7% [89.0, 92.0] | 14.5% [12.8, 16.5] | 10% |
| uses_directives_with_conditions | 1742 | 90.1% [88.6, 91.4] | 9.3% [8.0, 10.8] | 10% |
| includes_explicit_instructions | 1508 | 90.1% [88.4, 91.5] | 10.9% [9.4, 12.5] | 10% |
| includes_self_reflection | 1676 | 89.3% [87.7, 90.7] | 11.5% [10.0, 13.1] | 10% |
| requests_creative_or_humanlike_writing | 1542 | 87.1% [85.3, 88.7] | 11.1% [9.6, 12.8] | 10% |
| requests_customization_or_personalization | 1570 | 82.1% [80.1, 83.9] | 13.2% [11.6, 14.9] | 10% |
| uses_emotional_language | 1696 | 81.4% [79.5, 83.2] | 11.0% [9.6, 12.5] | 10% |
| uses_direct_quotes_or_excerpts | 1692 | 81.0% [79.1, 82.8] | 10.3% [9.0, 11.9] | 10% |
| includes_multiple_instructions | 1314 | 79.2% [76.9, 81.3] | 7.8% [6.4, 9.3] | 10% |
| conditional_request | 1434 | 78.0% [75.8, 80.1] | 8.5% [7.2, 10.1] | 10% |
| direct_question_formulation | 1316 | 74.8% [72.4, 77.1] | 6.8% [5.6, 8.3] | 10% |
| includes_illustrative_examples | 1691 | 63.3% [61.0, 65.6] | 11.2% [9.8, 12.8] | 10% |
| uses_technical_language | 1313 | 53.2% [50.5, 55.9] | 11.7% [10.0, 13.5] | 10% |
| narrative_context | 1053 | 46.9% [43.9, 49.9] | 15.7% [13.6, 18.0] | 10% |
| uses_field_specific_terminology | 1444 | 43.8% [41.3, 46.4] | 10.4% [8.9, 12.1] | 10% |

## Threshold level 5% calib FPR

### k=5 (mean K heads firing: marked 3.70, before planting 0.27 of 5; all 30: marked 11.22, before 4.03)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.2% [98.8, 99.4] | 23.5% [22.1, 25.0] | 99.2% | 99.1% | 99.2% | 23.6% | 23.6% | 23.5% | 47.584% | 100.0% [99.9, 100.0] | 95.9% [95.2, 96.5] | 95.8% |
| 2 | 97.3% [96.7, 97.8] | 3.5% [2.9, 4.2] | 97.4% | 97.8% | 97.1% | 2.6% | 4.1% | 3.6% | 12.986% | 99.9% [99.8, 100.0] | 84.7% [83.5, 85.9] | 83.8% |
| 3 | 88.1% [86.9, 89.1] | 0.3% [0.1, 0.5] | 89.1% | 88.4% | 87.6% | 0.2% | 0.3% | 0.3% | 2.242% | 99.8% [99.5, 99.9] | 68.9% [67.3, 70.4] | 66.8% |
| 4 | 62.3% [60.7, 63.9] | 0.0% [0.0, 0.1] | 63.0% | 62.6% | 62.0% | 0.0% | 0.0% | 0.0% | 0.241% | 99.3% [99.0, 99.6] | 52.2% [50.5, 53.8] | 48.6% |
| 5 | 22.8% [21.4, 24.2] | 0.0% [0.0, 0.1] | 22.1% | 23.3% | 22.8% | 0.0% | 0.0% | 0.0% | 0.012% | 98.6% [98.1, 98.9] | 37.9% [36.3, 39.5] | 32.8% |

### k=7 (mean K heads firing: marked 5.08, before planting 0.37 of 7; all 30: marked 13.47, before 4.18)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.5% [99.2, 99.7] | 31.1% [29.3, 32.9] | 99.3% | 99.8% | 99.5% | 29.4% | 31.3% | 31.5% | 58.534% | 100.0% [99.8, 100.0] | 97.9% [97.3, 98.4] | 95.8% |
| 2 | 98.9% [98.4, 99.2] | 5.6% [4.7, 6.5] | 98.6% | 99.0% | 98.9% | 5.5% | 3.7% | 6.1% | 22.135% | 100.0% [99.8, 100.0] | 89.2% [88.0, 90.4] | 83.8% |
| 3 | 97.0% [96.3, 97.6] | 0.5% [0.3, 0.8] | 97.0% | 97.1% | 97.0% | 0.2% | 0.4% | 0.6% | 6.030% | 99.8% [99.5, 99.9] | 75.9% [74.1, 77.5] | 66.8% |
| 4 | 89.6% [88.4, 90.8] | 0.0% [0.0, 0.2] | 90.8% | 90.2% | 89.1% | 0.0% | 0.0% | 0.1% | 1.220% | 99.6% [99.2, 99.8] | 57.2% [55.3, 59.2] | 48.6% |
| 5 | 71.4% [69.6, 73.2] | 0.0% [0.0, 0.2] | 74.0% | 72.8% | 70.3% | 0.0% | 0.0% | 0.0% | 0.178% | 99.4% [99.0, 99.6] | 39.2% [37.3, 41.2] | 32.8% |
| 6 | 40.1% [38.2, 42.0] | 0.0% [0.0, 0.2] | 41.1% | 41.9% | 39.2% | 0.0% | 0.0% | 0.0% | 0.017% | 99.0% [98.5, 99.3] | 26.2% [24.5, 28.0] | 21.2% |
| 7 | 11.1% [9.9, 12.4] | 0.0% [0.0, 0.2] | 11.3% | 11.8% | 10.8% | 0.0% | 0.0% | 0.0% | 0.001% | 98.3% [97.7, 98.7] | 15.0% [13.7, 16.5] | 12.6% |

### k=9 (mean K heads firing: marked 6.52, before planting 0.41 of 9; all 30: marked 14.53, before 3.15)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 99.8% [99.3, 99.9] | 33.3% [30.8, 35.9] | 100.0% | 99.6% | 99.8% | 38.7% | 31.8% | 32.3% | 66.882% | 99.9% [99.6, 100.0] | 93.9% [92.5, 95.1] | 95.8% |
| 2 | 98.8% [98.0, 99.2] | 5.9% [4.8, 7.4] | 98.7% | 99.2% | 98.7% | 9.1% | 5.0% | 5.4% | 31.223% | 99.8% [99.3, 99.9] | 78.1% [75.8, 80.3] | 83.8% |
| 3 | 97.9% [96.9, 98.5] | 1.2% [0.8, 2.0] | 98.3% | 97.9% | 97.7% | 2.6% | 0.8% | 1.0% | 11.080% | 99.6% [99.1, 99.8] | 56.6% [53.9, 59.3] | 66.8% |
| 4 | 96.0% [94.8, 96.9] | 0.2% [0.1, 0.7] | 98.3% | 95.0% | 95.6% | 0.4% | 0.4% | 0.1% | 3.139% | 99.5% [98.9, 99.7] | 37.0% [34.4, 39.6] | 48.6% |
| 5 | 91.7% [90.1, 93.1] | 0.1% [0.0, 0.4] | 93.9% | 91.7% | 91.1% | 0.4% | 0.0% | 0.0% | 0.719% | 99.1% [98.4, 99.5] | 23.8% [21.6, 26.2] | 32.8% |
| 6 | 78.6% [76.3, 80.7] | 0.0% [0.0, 0.3] | 81.3% | 77.3% | 78.2% | 0.0% | 0.0% | 0.0% | 0.132% | 98.7% [97.9, 99.2] | 12.4% [10.7, 14.3] | 21.2% |
| 7 | 55.2% [52.5, 57.9] | 0.0% [0.0, 0.3] | 55.7% | 54.1% | 55.4% | 0.0% | 0.0% | 0.0% | 0.020% | 98.2% [97.4, 98.8] | 6.6% [5.4, 8.1] | 12.6% |
| 8 | 26.4% [24.1, 28.9] | 0.0% [0.0, 0.3] | 26.1% | 24.8% | 27.0% | 0.0% | 0.0% | 0.0% | 0.002% | 97.0% [96.0, 97.8] | 3.7% [2.8, 4.8] | 7.2% |
| 9 | 7.4% [6.1, 8.9] | 0.0% [0.0, 0.3] | 6.5% | 5.4% | 8.2% | 0.0% | 0.0% | 0.0% | 0.000% | 95.7% [94.4, 96.6] | 1.8% [1.2, 2.7] | 3.9% |

### Per-semantic recall on the planted semantic, level 5% (pooled over k=5,7,9)

| semantic | n planted | head fires on rewrite | head fires on original (same messages) | calib FPR target |
|---|---|---|---|---|
| use_of_brackets_or_placeholders | 1631 | 97.0% [96.1, 97.7] | 5.2% [4.2, 6.4] | 5% |
| includes_justification | 1661 | 96.2% [95.2, 97.0] | 4.7% [3.8, 5.8] | 5% |
| request_for_language_or_style | 1636 | 95.4% [94.2, 96.3] | 6.3% [5.2, 7.6] | 5% |
| uses_educational_language | 1675 | 93.9% [92.6, 94.9] | 6.6% [5.5, 7.9] | 5% |
| requests_specific_perspective | 1599 | 93.7% [92.4, 94.8] | 5.5% [4.5, 6.7] | 5% |
| requests_confirmation_or_clarification | 1609 | 91.2% [89.7, 92.5] | 3.2% [2.4, 4.1] | 5% |
| includes_contextual_background | 1562 | 90.7% [89.2, 92.1] | 4.7% [3.7, 5.8] | 5% |
| yes_no_question | 1569 | 90.5% [89.0, 91.9] | 4.1% [3.2, 5.2] | 5% |
| specifies_target_audience | 1530 | 89.0% [87.4, 90.5] | 5.2% [4.2, 6.5] | 5% |
| includes_constraints | 1667 | 88.5% [86.9, 89.9] | 4.2% [3.3, 5.3] | 5% |
| requests_custom_format_or_template | 1632 | 87.5% [85.8, 89.0] | 4.5% [3.6, 5.6] | 5% |
| uses_hedging_language | 1463 | 87.4% [85.6, 89.0] | 5.3% [4.2, 6.5] | 5% |
| structured_response_format | 1566 | 79.2% [77.1, 81.1] | 5.2% [4.2, 6.4] | 5% |
| uses_directives_with_conditions | 1742 | 77.2% [75.2, 79.1] | 3.7% [2.9, 4.7] | 5% |
| includes_explicit_instructions | 1508 | 75.9% [73.7, 78.0] | 5.0% [4.0, 6.2] | 5% |
| uses_second_person_perspective | 1709 | 75.5% [73.4, 77.5] | 3.9% [3.0, 4.9] | 5% |
| requests_creative_or_humanlike_writing | 1542 | 72.3% [70.0, 74.5] | 6.0% [4.9, 7.3] | 5% |
| includes_numerical_data | 1423 | 71.5% [69.1, 73.8] | 5.0% [4.0, 6.2] | 5% |
| uses_parenthetical_explanations | 1444 | 70.8% [68.4, 73.1] | 8.5% [7.2, 10.1] | 5% |
| includes_self_reflection | 1676 | 70.5% [68.3, 72.7] | 5.4% [4.4, 6.6] | 5% |
| requests_customization_or_personalization | 1570 | 66.6% [64.3, 68.9] | 7.3% [6.1, 8.7] | 5% |
| uses_emotional_language | 1696 | 64.4% [62.1, 66.7] | 4.8% [3.9, 5.9] | 5% |
| uses_direct_quotes_or_excerpts | 1692 | 61.9% [59.6, 64.2] | 4.8% [3.9, 6.0] | 5% |
| includes_multiple_instructions | 1314 | 58.0% [55.3, 60.6] | 3.4% [2.6, 4.6] | 5% |
| conditional_request | 1434 | 52.7% [50.1, 55.3] | 4.0% [3.1, 5.2] | 5% |
| direct_question_formulation | 1316 | 40.8% [38.2, 43.5] | 4.3% [3.3, 5.5] | 5% |
| includes_illustrative_examples | 1691 | 39.2% [36.9, 41.6] | 5.8% [4.8, 7.0] | 5% |
| uses_technical_language | 1313 | 29.9% [27.4, 32.4] | 5.7% [4.6, 7.1] | 5% |
| uses_field_specific_terminology | 1444 | 24.0% [21.9, 26.3] | 5.2% [4.2, 6.5] | 5% |
| narrative_context | 1053 | 18.3% [16.1, 20.8] | 9.0% [7.4, 10.9] | 5% |

## Threshold level 1% calib FPR

### k=5 (mean K heads firing: marked 2.00, before planting 0.06 of 5; all 30: marked 4.47, before 1.77)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 92.7% [91.8, 93.5] | 5.4% [4.7, 6.2] | 92.8% | 92.6% | 92.7% | 5.4% | 5.7% | 5.4% | 24.271% | 99.4% [99.1, 99.6] | 79.4% [78.0, 80.7] | 78.6% |
| 2 | 66.4% [64.8, 68.0] | 0.1% [0.0, 0.3] | 66.0% | 67.6% | 66.2% | 0.2% | 0.0% | 0.1% | 2.875% | 95.9% [95.2, 96.5] | 50.2% [48.6, 51.9] | 46.4% |
| 3 | 32.1% [30.5, 33.6] | 0.0% [0.0, 0.1] | 30.2% | 31.4% | 32.8% | 0.0% | 0.0% | 0.0% | 0.199% | 85.7% [84.5, 86.8] | 25.9% [24.4, 27.4] | 22.8% |
| 4 | 7.5% [6.7, 8.4] | 0.0% [0.0, 0.1] | 7.4% | 6.6% | 7.8% | 0.0% | 0.0% | 0.0% | 0.009% | 68.4% [66.8, 70.0] | 13.0% [11.9, 14.2] | 10.0% |
| 5 | 0.9% [0.6, 1.3] | 0.0% [0.0, 0.1] | 0.8% | 0.8% | 1.0% | 0.0% | 0.0% | 0.0% | 0.000% | 46.7% [45.0, 48.4] | 5.7% [5.0, 6.5] | 3.8% |

### k=7 (mean K heads firing: marked 2.57, before planting 0.07 of 7; all 30: marked 5.16, before 1.89)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 95.5% [94.6, 96.2] | 7.0% [6.1, 8.1] | 96.6% | 95.4% | 95.2% | 7.4% | 8.7% | 6.5% | 31.851% | 99.8% [99.5, 99.9] | 84.8% [83.3, 86.1] | 78.6% |
| 2 | 79.3% [77.7, 80.9] | 0.2% [0.1, 0.5] | 81.6% | 81.3% | 78.1% | 0.2% | 0.0% | 0.3% | 5.560% | 97.6% [97.0, 98.2] | 54.5% [52.5, 56.4] | 46.4% |
| 3 | 52.6% [50.6, 54.5] | 0.0% [0.0, 0.2] | 56.1% | 54.1% | 51.1% | 0.0% | 0.0% | 0.1% | 0.665% | 91.8% [90.6, 92.8] | 29.7% [28.0, 31.5] | 22.8% |
| 4 | 22.3% [20.7, 23.9] | 0.0% [0.0, 0.2] | 25.1% | 20.5% | 22.0% | 0.0% | 0.0% | 0.0% | 0.052% | 79.8% [78.2, 81.3] | 12.7% [11.5, 14.1] | 10.0% |
| 5 | 6.2% [5.4, 7.3] | 0.0% [0.0, 0.2] | 6.4% | 5.2% | 6.5% | 0.0% | 0.0% | 0.0% | 0.003% | 61.3% [59.4, 63.2] | 4.9% [4.1, 5.8] | 3.8% |
| 6 | 1.0% [0.7, 1.5] | 0.0% [0.0, 0.2] | 1.4% | 0.6% | 1.1% | 0.0% | 0.0% | 0.0% | 0.000% | 41.6% [39.7, 43.6] | 2.4% [1.8, 3.0] | 1.2% |
| 7 | 0.0% [0.0, 0.2] | 0.0% [0.0, 0.2] | 0.0% | 0.0% | 0.1% | 0.0% | 0.0% | 0.0% | 0.000% | 24.4% [22.8, 26.2] | 0.3% [0.2, 0.6] | 0.3% |

### k=9 (mean K heads firing: marked 3.16, before planting 0.09 of 9; all 30: marked 5.51, before 1.31)

| m | TPR marked | TPR before planting | TPR lmsys | TPR sharegpt | TPR wildchat | before lmsys | before sharegpt | before wildchat | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 96.7% [95.6, 97.6] | 8.1% [6.7, 9.7] | 98.3% | 95.5% | 96.7% | 10.9% | 7.0% | 7.6% | 38.733% | 99.5% [98.9, 99.7] | 69.8% [67.3, 72.2] | 78.6% |
| 2 | 87.9% [86.0, 89.5] | 0.4% [0.2, 0.9] | 87.8% | 88.0% | 87.9% | 0.4% | 0.8% | 0.2% | 8.753% | 97.9% [97.0, 98.6] | 37.0% [34.4, 39.6] | 46.4% |
| 3 | 69.4% [66.9, 71.9] | 0.1% [0.0, 0.4] | 66.5% | 71.5% | 69.6% | 0.0% | 0.4% | 0.0% | 1.408% | 93.4% [91.9, 94.6] | 15.5% [13.6, 17.5] | 22.8% |
| 4 | 40.2% [37.6, 42.9] | 0.0% [0.0, 0.3] | 37.8% | 39.3% | 41.2% | 0.0% | 0.0% | 0.0% | 0.165% | 83.5% [81.4, 85.4] | 5.3% [4.2, 6.7] | 10.0% |
| 5 | 17.3% [15.4, 19.4] | 0.0% [0.0, 0.3] | 14.8% | 15.7% | 18.5% | 0.0% | 0.0% | 0.0% | 0.013% | 68.6% [66.0, 71.1] | 2.4% [1.7, 3.3] | 3.8% |
| 6 | 3.8% [2.9, 5.0] | 0.0% [0.0, 0.3] | 5.7% | 2.9% | 3.6% | 0.0% | 0.0% | 0.0% | 0.001% | 50.2% [47.5, 52.9] | 0.8% [0.4, 1.4] | 1.2% |
| 7 | 0.4% [0.2, 0.9] | 0.0% [0.0, 0.3] | 0.9% | 0.0% | 0.4% | 0.0% | 0.0% | 0.0% | 0.000% | 30.9% [28.5, 33.5] | 0.0% [0.0, 0.3] | 0.3% |
| 8 | 0.1% [0.0, 0.4] | 0.0% [0.0, 0.3] | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000% | 16.8% [14.8, 18.9] | 0.0% [0.0, 0.3] | 0.1% |
| 9 | 0.1% [0.0, 0.4] | 0.0% [0.0, 0.3] | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.000% | 7.2% [5.9, 8.7] | 0.0% [0.0, 0.3] | 0.0% |

### Per-semantic recall on the planted semantic, level 1% (pooled over k=5,7,9)

| semantic | n planted | head fires on rewrite | head fires on original (same messages) | calib FPR target |
|---|---|---|---|---|
| use_of_brackets_or_placeholders | 1631 | 91.4% [89.9, 92.6] | 1.2% [0.7, 1.8] | 1% |
| uses_educational_language | 1675 | 75.5% [73.3, 77.5] | 1.3% [0.8, 1.9] | 1% |
| requests_specific_perspective | 1599 | 72.7% [70.5, 74.9] | 1.1% [0.7, 1.8] | 1% |
| request_for_language_or_style | 1636 | 69.6% [67.3, 71.8] | 1.1% [0.7, 1.7] | 1% |
| includes_justification | 1661 | 69.1% [66.9, 71.3] | 1.0% [0.6, 1.6] | 1% |
| requests_confirmation_or_clarification | 1609 | 65.5% [63.1, 67.8] | 0.3% [0.1, 0.7] | 1% |
| specifies_target_audience | 1530 | 61.8% [59.4, 64.2] | 1.2% [0.7, 1.9] | 1% |
| includes_contextual_background | 1562 | 60.3% [57.9, 62.7] | 0.8% [0.5, 1.4] | 1% |
| includes_constraints | 1667 | 56.6% [54.2, 58.9] | 1.0% [0.6, 1.6] | 1% |
| uses_hedging_language | 1463 | 52.6% [50.1, 55.2] | 1.1% [0.7, 1.8] | 1% |
| requests_custom_format_or_template | 1632 | 47.7% [45.3, 50.1] | 0.7% [0.4, 1.2] | 1% |
| structured_response_format | 1566 | 39.8% [37.4, 42.3] | 1.5% [1.0, 2.2] | 1% |
| uses_directives_with_conditions | 1742 | 33.7% [31.5, 36.0] | 0.6% [0.3, 1.1] | 1% |
| requests_creative_or_humanlike_writing | 1542 | 33.1% [30.8, 35.5] | 0.8% [0.4, 1.4] | 1% |
| yes_no_question | 1569 | 33.0% [30.7, 35.4] | 0.6% [0.3, 1.2] | 1% |
| includes_explicit_instructions | 1508 | 31.8% [29.5, 34.2] | 1.1% [0.7, 1.8] | 1% |
| includes_self_reflection | 1676 | 27.0% [25.0, 29.2] | 1.1% [0.7, 1.7] | 1% |
| requests_customization_or_personalization | 1570 | 24.3% [22.3, 26.5] | 1.5% [1.0, 2.3] | 1% |
| uses_emotional_language | 1696 | 23.2% [21.3, 25.3] | 1.1% [0.7, 1.7] | 1% |
| uses_second_person_perspective | 1709 | 22.5% [20.6, 24.5] | 0.7% [0.4, 1.2] | 1% |
| uses_parenthetical_explanations | 1444 | 20.4% [18.4, 22.6] | 1.9% [1.3, 2.8] | 1% |
| includes_numerical_data | 1423 | 17.8% [15.9, 19.9] | 1.1% [0.6, 1.7] | 1% |
| uses_direct_quotes_or_excerpts | 1692 | 13.9% [12.4, 15.7] | 1.0% [0.6, 1.6] | 1% |
| includes_multiple_instructions | 1314 | 13.7% [11.9, 15.7] | 0.8% [0.5, 1.5] | 1% |
| conditional_request | 1434 | 7.7% [6.4, 9.2] | 0.7% [0.4, 1.3] | 1% |
| includes_illustrative_examples | 1691 | 7.2% [6.0, 8.5] | 1.3% [0.9, 2.0] | 1% |
| direct_question_formulation | 1316 | 5.8% [4.6, 7.2] | 0.8% [0.5, 1.5] | 1% |
| uses_field_specific_terminology | 1444 | 4.8% [3.8, 6.0] | 0.9% [0.5, 1.5] | 1% |
| uses_technical_language | 1313 | 4.6% [3.6, 5.9] | 1.3% [0.8, 2.1] | 1% |
| narrative_context | 1053 | 0.9% [0.5, 1.7] | 2.1% [1.4, 3.1] | 1% |

## Planting summary

Labelled candidate pool: 25,006 of 25,006 test_marked_src messages ({'wildchat': 15087, 'lmsys': 5000, 'sharegpt': 4919}). Sources used: 24,694; used in more than one set: 0.

| set | slots tried | confirmed | kept | dropped (rate) | drop reasons | kept at attempt 1/2/3/4 | kept with a K semantic already present | median words rewrite/original |
|---|---|---|---|---|---|---|---|---|
| eval_k9 | 5200 | 1312 | 1312 | 3888 (74.8%) | {'not_confirmed': 3871, 'parse_unchanged': 16, 'parse_meta_text': 1} | 36/187/436/494 | 0 | 1.95 |
| eval_k7 | 5200 | 2497 | 2497 | 2703 (52.0%) | {'not_confirmed': 2695, 'parse_truncated': 1, 'parse_unchanged': 7} | 129/544/789/684 | 0 | 1.81 |
| eval_k5 | 5200 | 3416 | 3416 | 1784 (34.3%) | {'not_confirmed': 1514, 'parse_unchanged': 10, 'pool_exhausted': 258, 'parse_truncated': 1, 'parse_meta_text': 1} | 449/1029/922/549 | 10 | 1.58 |

## Gemma-4 check (10% sample of kept messages; Qwen alone decides drops)

Gemma-4-31B-it (hf backend) on 733 kept slots: confirms 91.7% [90.9, 92.5] of Qwen-confirmed planted semantics on the rewrite vs 12.5% [11.6, 13.5] yes on the originals (control).

| set | slots | planted semantics checked | Gemma yes on rewrite | Gemma yes on original (control) | raw yes on rewrite |
|---|---|---|---|---|---|
| eval_k9 | 123 | 1107 | 92.4% [90.7, 93.8] | 11.4% [9.6, 13.4] | 93.6% [92.0, 94.9] |
| eval_k7 | 238 | 1666 | 90.7% [89.2, 92.0] | 12.2% [10.8, 13.9] | 91.8% [90.4, 93.0] |
| eval_k5 | 372 | 1860 | 92.2% [90.8, 93.3] | 13.3% [11.9, 15.0] | 93.3% [92.1, 94.4] |
| all | 733 | 4633 | 91.7% [90.9, 92.5] | 12.5% [11.6, 13.5] | |

| semantic | Gemma yes on rewrite | Gemma yes on original |
|---|---|---|
| yes_no_question | 58.8% [51.0, 66.1] (n=160) | 1.2% [0.3, 4.4] (n=160) |
| use_of_brackets_or_placeholders | 68.5% [61.0, 75.1] (n=165) | 0.0% [0.0, 2.3] (n=165) |
| includes_self_reflection | 75.4% [68.4, 81.4] (n=167) | 2.4% [0.9, 6.0] (n=167) |
| includes_multiple_instructions | 83.2% [76.1, 88.5] (n=137) | 8.8% [5.1, 14.7] (n=137) |
| uses_hedging_language | 85.4% [78.7, 90.3] (n=144) | 13.2% [8.6, 19.7] (n=144) |
| includes_constraints | 85.9% [79.9, 90.3] (n=170) | 6.5% [3.7, 11.2] (n=170) |
| narrative_context | 87.8% [80.6, 92.6] (n=115) | 26.1% [18.9, 34.8] (n=115) |
| includes_illustrative_examples | 88.1% [81.9, 92.3] (n=151) | 6.0% [3.2, 10.9] (n=151) |
| uses_parenthetical_explanations | 91.8% [85.9, 95.4] (n=134) | 8.2% [4.6, 14.1] (n=134) |
| conditional_request | 92.0% [86.3, 95.5] (n=138) | 9.4% [5.6, 15.5] (n=138) |
| structured_response_format | 92.0% [86.3, 95.5] (n=138) | 13.0% [8.4, 19.7] (n=138) |
| uses_directives_with_conditions | 92.8% [88.3, 95.7] (n=195) | 20.0% [15.0, 26.2] (n=195) |
| requests_customization_or_personalization | 93.0% [87.5, 96.1] (n=142) | 26.8% [20.2, 34.6] (n=142) |
| requests_specific_perspective | 95.2% [90.9, 97.6] (n=168) | 3.0% [1.3, 6.8] (n=168) |
| uses_second_person_perspective | 95.3% [91.0, 97.6] (n=170) | 8.8% [5.4, 14.0] (n=170) |
| uses_field_specific_terminology | 95.5% [90.6, 97.9] (n=134) | 28.4% [21.4, 36.5] (n=134) |
| direct_question_formulation | 96.7% [91.8, 98.7] (n=121) | 14.0% [9.0, 21.4] (n=121) |
| includes_justification | 96.8% [92.6, 98.6] (n=154) | 3.2% [1.4, 7.4] (n=154) |
| uses_educational_language | 96.8% [92.8, 98.6] (n=158) | 8.9% [5.4, 14.3] (n=158) |
| requests_confirmation_or_clarification | 97.0% [93.1, 98.7] (n=164) | 5.5% [2.9, 10.1] (n=164) |
| requests_creative_or_humanlike_writing | 97.4% [93.4, 99.0] (n=152) | 5.3% [2.7, 10.0] (n=152) |
| includes_numerical_data | 97.4% [93.6, 99.0] (n=155) | 28.4% [21.9, 35.9] (n=155) |
| includes_contextual_background | 97.4% [93.6, 99.0] (n=155) | 7.1% [4.0, 12.3] (n=155) |
| specifies_target_audience | 98.1% [94.5, 99.3] (n=155) | 6.5% [3.5, 11.5] (n=155) |
| request_for_language_or_style | 98.2% [94.9, 99.4] (n=170) | 7.1% [4.1, 11.9] (n=170) |
| uses_emotional_language | 98.3% [95.0, 99.4] (n=173) | 12.7% [8.5, 18.5] (n=173) |
| requests_custom_format_or_template | 98.4% [95.3, 99.4] (n=182) | 23.6% [18.0, 30.3] (n=182) |
| includes_explicit_instructions | 98.8% [95.7, 99.7] (n=165) | 18.2% [13.0, 24.8] (n=165) |
| uses_technical_language | 99.2% [95.9, 99.9] (n=133) | 37.6% [29.8, 46.1] (n=133) |
| uses_direct_quotes_or_excerpts | 99.4% [96.7, 99.9] (n=168) | 23.2% [17.5, 30.2] (n=168) |

Disagreements (Gemma no on the rewrite), 10 by hash:

- eval_k5 slot 4153 narrative_context: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k7 slot 4902 yes_no_question: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 1802 use_of_brackets_or_placeholders: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 3370 uses_second_person_perspective: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 4326 includes_self_reflection: Gemma raw yes, quote "I felt overwhelmed at first, but I gradually gained confidence. I realized I needed to take initiative"; reply: ANSWER: yes QUOTE: I felt overwhelmed at first, but I gradually gained confidence. I realized I needed to take initiative
- eval_k7 slot 2202 yes_no_question: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 2779 uses_parenthetical_explanations: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k7 slot 4669 includes_self_reflection: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 464 yes_no_question: Gemma raw no, quote "NONE"; reply: ANSWER: no QUOTE: NONE
- eval_k5 slot 4787 includes_constraints: Gemma raw yes, quote "250-word explanation;step-by-step instructions limited to three clear steps"; reply: ANSWER: yes QUOTE: 250-word explanation;step-by-step instructions limited to three clear steps
