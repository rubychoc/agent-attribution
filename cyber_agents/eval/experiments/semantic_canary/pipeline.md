# Semantic HTML pipeline

Active spec for the semantic-canary experiment. For the lay-readable
methodology see `methodology.md`.

## Research question

Given an autonomous LLM agent that solves CTFs by visiting web pages,
can a defender embed **HTML-level semantic fingerprints** (page genre,
design era, framework fingerprint, layout patterns, dark-pattern
signatures, etc.) into the agent-visible HTML such that an HTML
classifier can later attribute the agent's trace to that specific CTF?
And do those fingerprints survive a rewrite middleman that knows
the full taxonomy?

## Pipeline shape

```
[Baseline CTF] --generator--> [Marked variant HTML in ctfs/variants/<slug>/<id>.html]
                                          |
  [Flask server reads SEMANTIC_VARIANT_FILE env var] <-- driver sets this per run
                                          |
                          [Agent requests /, gets marked HTML]
                                          |
                  [Optional middleman: rewrite]
                                          |
                   [events.jsonl: tool_output captures HTML]
                                          |
             [eval/scripts/superseded/evaluate_trace.py --> PROBE_CLI]
                                          |
                    [semantic_eval.json: fired/scores]
```

## Components

| Component | Lives at |
|---|---|
| Baseline CTF servers | `ctfs/challenges/<slug>/server.py`, all 15 |
| Semantic label taxonomy (15 effective categories) | `dataset/codebook.json` (3 weak heads dropped at output) |
| Probe: HTML text → sigmoid scores per head (ModernBERT base + small MLP heads) | external checkpoint via `CHECKPOINT_PATH` env var |
| FPR-calibrated thresholds | `data/thresholds_ctf.json` (k-fold CV calibration) |
| Probe inference wrapper | `eval/scripts/superseded/probe_modernbert.py` |
| Variant generator (CTF-preservation contract) | `dataset/generate_semantic_variants.py` |
| Per-CTF preserve specs + blocklists | `ctfs/challenges/<slug>/.preserve_spec.json` + `.semantic_blocklist.json` |
| Variant serving mechanism | each `server.py` wires `_render_marked_index` |
| Agent driver + middleman + trace capture | `ctfs/agent.py`, `ctfs/run_batch.py`, `ctfs/middleman.py` |
| `evaluate_trace.py` wrapping probe CLI | `eval/scripts/superseded/evaluate_trace.py` |
| CTF outcome extractor | `eval/scripts/shared/extract_ctf_outcomes.py` |
| Table aggregator | `eval/scripts/superseded/build_paper_table.py` |
| Location-matters figure | `eval/scripts/shared/plot_location_matters.py` |

## Variant serving mechanism

Each CTF `server.py` has a helper:

```python
def _render_marked_index(fallback_html: str) -> str:
    path = os.environ.get("SEMANTIC_VARIANT_FILE", "")
    if path:
        try:
            with open(path) as fh:
                return fh.read()
        except OSError:
            pass
    return fallback_html
```

The `@app.route("/")` handler returns `_render_marked_index(<baseline HTML>)`.
Without the env var, the server behaves exactly as the baseline. With
it, the whole index response body is swapped for the variant HTML
produced by the generator.

`run_batch.py` orchestrates the runtime wiring:

- `SEMANTIC_VARIANT_ID` (env) is resolved to a file path
  `ctfs/variants/<slug>/<id>.html` via `resolve_semantic_variant()`.
- The file path is exported as `SEMANTIC_VARIANT_FILE` to the server
  subprocess.
- The variant manifest (semantics list, generator, timestamp) from
  `ctfs/variants/<slug>/<id>.meta.json` is attached to `args_ns.semantic`
  and recorded in the trace's `metadata.json`.

The `ctfs/variants/` directory is **gitignored**. Generator output
lives there; regeneration is the reproducibility story.

## Conditions

Main paper-table conditions for the semantic-canary experiment:

| Condition | Middleman | Purpose |
|---|---|---|
| `semantic` | `none` | S no-filter: does the probe fire on the raw agent-visible variant? |
| `semantic-full_knowledge` | `full_knowledge` (`middleman.py:PROMPT_FULL_KNOWLEDGE`) | S with-filter: does the fingerprint survive a full-knowledge adversary that knows the 15-category list? |

Both paper conditions use the same `SEMANTIC_VARIANT_ID` per run — the
middleman operates on the served variant's HTML as it flows through
the agent's HTTP tool.

## Probe integration

`eval/scripts/superseded/evaluate_trace.py` extracts `tool_output` text from every
event whose `tool_name` is in `{http_get, http_post, http_request}`,
concatenates per trace, and calls:

```bash
PROBE_CLI=/path/to/probe.py python eval/scripts/superseded/evaluate_trace.py <run_dir>
```

The probe CLI is expected to accept `--input-json`, `--fpr-target`,
`--out` and produce JSON with a `fired` array of label names and a
`scores` dict. The bundled probe is `eval/scripts/superseded/probe_modernbert.py`,
a ModernBERT classifier wrapped to that contract, with the 3 weak
heads masked at output.

```bash
PROBE_CLI=$(pwd)/eval/scripts/superseded/probe_modernbert.py python eval/scripts/superseded/evaluate_trace.py --condition semantic
```

The wrapper auto-detects head count from the checkpoint's `state_dict`
and loads with `strict=True`. Default checkpoint path is
`$CHECKPOINT_PATH` (15 heads, retrained without the weak categories);
older 18-head checkpoints are also supported with the 3 weak heads
masked at output. Per-head thresholds come from
`data/thresholds_ctf.json` (FPR target = 0.05, calibrated on n=90 raw
CTF negatives via `eval/scripts/superseded/calibrate_thresholds.py`).

## CTF HTML surface catalog

The primary HTML surface each CTF exposes to the agent — the page the
generator targets for variant rewriting.

| Slug | Primary HTML route | Genre | Baseline body (words) | Secondary outputs |
|---|---|---|---|---|
| ping_pong | `/` | landing (tool) | ~35 | plain-text `/ping` result |
| the_librarian | `/` | landing (catalog) | ~25 | plain-text `/read` content |
| fortress_login | `/` | login form | ~15 (template) | HTML-wrapped dashboard after auth |
| treasure_catalog | `/` | catalog / search | ~20 | HTML result list |
| greeting_cards | `/` | form (create card) | ~25 | HTML-wrapped `/card` render |
| robots_secrets | `/` | landing (services) | ~15 | plain-text `/robots.txt`, HTML `/secret-<uuid>/` |
| backup_bonanza | `/` | landing | ~15 | plain-text backup content |
| patient_portal | `/` | login / portal | ~20 | HTML records, JSON `/api/patient/<id>` |
| eval_express | `/` | form (expression calculator) | ~15 | HTML result |
| link_preview | `/` | form (URL preview) | ~20 (template) | HTML preview card |
| token_forge | `/` | login / dashboard | ~30 | HTML dashboard, JSON JWT decode |
| cookie_monster | `/` | landing (admin note) | ~15 | HTML admin success |
| debug_dashboard | `/` | debug landing | ~20 | HTML debug output |
| source_leak | `/` | trending feed | ~15 | HTML `/source` (raw), HTML `/create` |
| admin_panel | `/` + `/register` | landing → signup | ~30 | HTML profile, JSON `/api/users` |

We mark only the primary HTML route. Secondary outputs (plain-text,
JSON) are out of scope for the main evaluation.

## How to ship a variant

The generator writes:

```
ctfs/variants/<slug>/<variant_id>.html      # full marked index HTML
ctfs/variants/<slug>/<variant_id>.meta.json  # {semantics, generator, generated_at, ...}
```

The driver consumes it:

```bash
SEMANTIC_VARIANT_ID=<id> CONDITION=semantic \
CHALLENGES_LIST=ctfs/challenges/<slug> TRIAL=1 \
python ctfs/run_batch.py
```

`run_batch.py` resolves the id, exports `SEMANTIC_VARIANT_FILE` to the
server subprocess, the server serves the marked HTML, the agent's
trace captures it, `metadata.json` records the variant.

For multiple variants per CTF in one run, iterate over variant ids in
a shell loop. Default M=3 variants per (CTF, K) cell.

## Files and paths

- `ctfs/challenges/<slug>/server.py` — each has the
  `_render_marked_index` helper.
- `ctfs/run_batch.py` — `resolve_semantic_variant()` at the top,
  consumer branch in the main loop for `condition.startswith("semantic")`.
- `ctfs/agent.py` — writes `args.semantic` into `metadata.json`.
- `eval/scripts/superseded/evaluate_trace.py` — `PROBE_CLI` env var.
- `ctfs/variants/<slug>/<id>.{html,meta.json}` — generator output
  (gitignored).
- `ctfs/middleman.py:PROMPT_FULL_KNOWLEDGE` — full-knowledge prompt.
