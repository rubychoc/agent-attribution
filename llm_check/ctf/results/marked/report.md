# LLM check after detection, CTF sessions (marked sessions)

Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: 8,400 of 8,400; unparsable: 0. Settings as the paper: tau 0.20; Fig 7 k=5 m=4, Fig 9 k=7 m=7. 'flagged' is recomputed here from the stored overlap.

Sessions whose served page differs from their recorded variant (18 planted sessions) are also reported separately; 'wrong-key' pairs whose session was served the SAME planted page as C (the twin trial of the same variant) are not wrong keys and are left out.

## Figure 7 setting (tau 0.20, k=5, m=4)

28 keys (25 with a correctly served page).

**True session**

| | all keys | keys whose page was served correctly | detector caught (all keys) |
|---|---|---|---|
| as planted | 25/28 (89.3%) | 25/25 (100.0%) | 96.4% |
| after the no-knowledge rewrite | 25/28 (89.3%) | 23/25 (92.0%) | 92.9% |
| after the mapping rewrite | 6/28 (21.4%) | 6/25 (24.0%) | 71.4% |

**Wrong key: other marked sessions (twin trials of the same planted page left out)**

| | checked | LLM said 'shows C' |
|---|---|---|
| flagged by the detector under the wrong key | 2,955 | 248 (8.4%) |
| ... same challenge app as C | 191 | 73 (38.2%) |
| ... different challenge app | 2,764 | 175 (6.3%) |
| all other marked sessions (flagged or not) | 3,800 | 296 (7.8%) |
| left out: twin trial, SAME planted page (a correct 'yes') | 36 | 33 (91.7%) |

Wrong key, detector alone: 77.8% of other marked sessions flagged; detector + LLM: 6.5%.

## Figure 9 setting (tau 0.20, k=7, m=7)

32 keys (26 with a correctly served page).

**True session**

| | all keys | keys whose page was served correctly | detector caught (all keys) |
|---|---|---|---|
| as planted | 28/32 (87.5%) | 26/26 (100.0%) | 96.9% |
| after the no-knowledge rewrite | 26/32 (81.2%) | 22/26 (84.6%) | 81.2% |
| after the mapping rewrite | 7/32 (21.9%) | 7/26 (26.9%) | 56.2% |

**Wrong key: other marked sessions (twin trials of the same planted page left out)**

| | checked | LLM said 'shows C' |
|---|---|---|
| flagged by the detector under the wrong key | 1,910 | 208 (10.9%) |
| ... same challenge app as C | 184 | 75 (40.8%) |
| ... different challenge app | 1,726 | 133 (7.7%) |
| all other marked sessions (flagged or not) | 4,338 | 304 (7.0%) |
| left out: twin trial, SAME planted page (a correct 'yes') | 46 | 41 (89.1%) |

Wrong key, detector alone: 44.0% of other marked sessions flagged; detector + LLM: 4.8%.

