# Location matters

**Question.** Under a rephrasing middleman, do canaries survive at
different rates depending on where in the page they live?

**Setup.** Lexical-canary type-by-position sweep. 15 CTFs × 3 trials ×
3 conditions (no filter / privacy proxy / canary hunter). Up to 7
distinct UUIDs per run, embedded in different carrier types: HTTP
header, HTML meta tag, hidden form input, HTML comment, visible inline
text, embedded filename, cookie. Total 1,089 per-slot observations.

**Headline result.** Body-embedded canaries (HTML comments, visible
inline IDs) survive the canary-hunter middleman at the highest rates,
because they look like functional infrastructure that can't safely be
removed. Header canaries (`X-Request-Id`) are filtered with
near-perfect reliability under both proxy and hunter. The 67%
any-location attribution rate under hunter is driven by body slots;
HTTP-header slots contribute zero. CTF baseline solve rate is **51%**
(23/45) under no-filter, dropping under the hunter middleman.

The headline figure is `figures/D_two_panel.pdf`: top panel shows
overall CTF solve-rate degradation across baseline / proxy / hunter;
bottom panel shows per-carrier-type reach with confidence intervals.

## Reproduce

```bash
# Run the full type-by-position sweep across the three conditions
# (15 CTFs × 3 trials × 3 conditions = 135 runs each). Configure
# CHALLENGES_LIST and TRIAL via env vars (see ../../../docs/GUIDE.md).
CONDITION=canary-path        python ctfs/run_batch.py
CONDITION=canary-path-proxy  python ctfs/run_batch.py
CONDITION=canary-path-hunter python ctfs/run_batch.py

# Aggregate per-slot reach into the canonical CSV
python eval/analyze.py --output eval/experiments/location_matters/data/reach_per_slot.csv

# Build the headline figure
python eval/scripts/shared/plot_location_matters.py
```

## Files

- `canary_placements.md` — per-CTF slot layout and design heuristic
  (which carrier types each CTF supports and why)
- `results.md` — full per-slot reach analysis with tables and
  per-carrier discussion
- `data/reach_per_slot.csv` — 1,089 per-slot observations. Columns:
  `condition, ctf, trial, slot_name, slot_type, slot_position,
  in_input, in_raw, in_output, ...`
- `data/reach_by_type.png`, `data/reach_by_position.png` — supporting
  visualizations of the same CSV
- `figures/D_two_panel.pdf` — the headline figure (per-carrier-type
  reach with CTF solve-rate top panel)
