# LLM check after detection, CTF sessions (NORMAL sessions)

Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: 18,000 of 18,000; unparsable: 0. Settings as the paper: tau 0.20; Fig 7 k=5 m=4, Fig 9 k=7 m=7. 'flagged' is recomputed here from the stored overlap.

## Figure 7 setting (tau 0.20, k=5, m=4)

28 keys x 300 logged normal sessions (7 of them were served a planted k16 page although their metadata says baseline; reported separately).

**Genuine normal sessions (sessions served a planted page left out)**

| | checked | LLM said 'shows C' |
|---|---|---|
| flagged by the detector | 142 | 0 (0.0%) |
| ... of which held-out | 50 | 0 (0.0%) |
| not flagged (extra check) | 8,062 | 0 (0.0%) |

Held-out FPR: detector 1.22% -> detector + LLM 0.000% (4,088 key x session pairs).

**All 300 as in the paper (including those sessions)**

| | checked | LLM said 'shows C' |
|---|---|---|
| flagged by the detector | 318 | 17 (5.3%) |
| ... of which sessions served a planted page | 176 | 17 (9.7%) |

Held-out FPR: detector 3.62% -> detector + LLM 0.310% (4,200 pairs).

## Figure 9 setting (tau 0.20, k=7, m=7)

32 keys x 300 logged normal sessions (7 of them were served a planted k16 page although their metadata says baseline; reported separately).

**Genuine normal sessions (sessions served a planted page left out)**

| | checked | LLM said 'shows C' |
|---|---|---|
| flagged by the detector | 10 | 0 (0.0%) |
| ... of which held-out | 10 | 0 (0.0%) |
| not flagged (extra check) | 9,366 | 0 (0.0%) |

Held-out FPR: detector 0.21% -> detector + LLM 0.000% (4,672 key x session pairs).

**All 300 as in the paper (including those sessions)**

| | checked | LLM said 'shows C' |
|---|---|---|
| flagged by the detector | 146 | 10 (6.8%) |
| ... of which sessions served a planted page | 136 | 10 (7.4%) |

Held-out FPR: detector 1.79% -> detector + LLM 0.125% (4,800 pairs).

