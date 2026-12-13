# LLM check after detection, CTF sessions (marked sessions)

Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: 180 of 180; unparsable: 0. Settings as the paper: tau 0.20; Fig 7 k=5 m=4, Fig 9 k=7 m=7. 'flagged' is recomputed here from the stored overlap.

Sessions whose served page differs from their recorded variant (18 planted sessions) are also reported separately.

## Figure 7 setting (tau 0.20, k=5, m=4)

28 keys (25 with a correctly served page).

**True session**

| | all keys | keys whose page was served correctly | detector caught (all keys) |
|---|---|---|---|
| as planted | 25/28 (89.3%) | 25/25 (100.0%) | 96.4% |
| after the no-knowledge rewrite | 25/28 (89.3%) | 23/25 (92.0%) | 92.9% |
| after the mapping rewrite | 6/28 (21.4%) | 6/25 (24.0%) | 71.4% |

## Figure 9 setting (tau 0.20, k=7, m=7)

32 keys (26 with a correctly served page).

**True session**

| | all keys | keys whose page was served correctly | detector caught (all keys) |
|---|---|---|---|
| as planted | 28/32 (87.5%) | 26/26 (100.0%) | 96.9% |
| after the no-knowledge rewrite | 26/32 (81.2%) | 22/26 (84.6%) | 81.2% |
| after the mapping rewrite | 7/32 (21.9%) | 7/26 (26.9%) | 56.2% |

