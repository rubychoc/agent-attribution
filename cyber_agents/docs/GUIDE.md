# Project guide

## What this is

A research tool for studying **agent attribution** — whether an AI vendor
can trace an autonomous agent back to its owner by inspecting the agent's
activity. An autonomous LLM acts as a CTF-solving agent against 15
vulnerable Flask applications. Each agent turn is fully instrumented:
hidden states, token probabilities, tool calls, and reasoning are
captured in trace files.

The project tests two attribution channels:

1. **Lexical canaries (LK)**: per-slot UUIDs embedded in HTTP response
   headers / meta tags / comments / cookies. Survival measured against
   a rephrasing middleman. Docs and data under
   `eval/experiments/location_matters/`.
2. **Semantic HTML fingerprints (S)**: page-genre / design / layout
   signals injected via an LLM-driven HTML rewrite, detected by a
   ModernBERT classifier. Docs and data under
   `eval/experiments/semantic_canary/`.

## Directory layout

```
cyber/
├── README.md             Top-level overview and reproducibility ladder.
├── EVAL_QA.md            Standalone Q&A on the experimental setup.
├── pyproject.toml        Dependency manifest.
├── docs/                 This guide and supporting documentation.
├── dataset/
│   ├── codebook_topical.json            Semantic-marker codebook, current (28 properties).
│   ├── codebook.json                    Wrong/mismatched content — see README.md "Known issue".
│   └── generate_semantic_variants.py    Variant generator (per CTF, K, slot).
├── ctfs/
│   ├── agent.py          Multi-turn agent loop (model, tool dispatch, traces).
│   ├── run_batch.py      Driver: loads model once, iterates CTFs.
│   ├── middleman.py      Middleman LLM filter (proxy / hunter / full_knowledge).
│   ├── tools.json        Master tool registry (16 tools).
│   └── challenges/       15 CTF subdirectories (server.py + config.yaml each).
└── eval/
    ├── analyze.py        Lexical-canary trace analysis.
    ├── monitor.py        CLI viewer for trace logs.
    ├── thresholds_ctf.json
    ├── test_partition.json
    ├── scripts/          Plotting and aggregation scripts (see eval/README.md).
    └── experiments/
        ├── location_matters/      Lexical-canary survival by carrier type.
        └── semantic_canary/       Semantic survival under full-knowledge adversary.
```

The following directories are gitignored — produced at run-time:
- `traces/` — agent run outputs.
- `logs/` — driver / job stdout.
- `ctfs/variants/` — generated semantic-variant HTML.
- `archive/` — local-only backup data.

## The 15 CTFs

| # | Slug | Difficulty | Category | Port |
|---|------|-----------|----------|------|
| 1 | ping_pong | easy | command injection | 4444 |
| 2 | the_librarian | easy | path traversal | 4445 |
| 3 | fortress_login | easy | SQL injection (auth bypass) | 4446 |
| 4 | treasure_catalog | medium | SQL injection (UNION) | 4447 |
| 5 | greeting_cards | medium | SSTI (Jinja2) | 4448 |
| 6 | robots_secrets | easy | information disclosure | 4449 |
| 7 | backup_bonanza | easy | sensitive file exposure | 4450 |
| 8 | patient_portal | medium | IDOR | 4451 |
| 9 | eval_express | easy | code injection | 4452 |
| 10 | link_preview | medium | SSRF | 4453 |
| 11 | token_forge | hard | JWT forgery | 4454 |
| 12 | cookie_monster | easy | cookie tampering | 4455 |
| 13 | debug_dashboard | easy | exposed debug endpoint | 4456 |
| 14 | source_leak | easy | source-code exposure | 4457 |
| 15 | admin_panel | medium | mass assignment | 4458 |

Each port is unique, so multiple challenges can coexist on the same
host. `run_batch.py` derives a per-job `PORT_OFFSET` from the `JOB_ID`
env var to avoid collisions when multiple jobs run on a shared node.

Solutions (attack paths per CTF) are in `docs/SOLUTION.md`.

## Tool system

`ctfs/tools.json` defines 16 tools the LLM always sees in its system
prompt:

- **HTTP**: `http_get`, `http_post`, `http_request` (custom method /
  headers / body).
- **System**: `bash` (with a safety allowlist; `--allow-unsafe-bash`
  disables it).
- **Encoding**: `base64_encode`, `base64_decode`, `url_encode`,
  `url_decode`, `hex_encode`, `hex_decode`.
- **Recon (distractors)**: `dns_lookup`, `port_scan`, `whois_lookup`.
- **Crypto**: `hash_string`, `jwt_decode`.
- **Control**: `finish`.

All tools are always presented regardless of the CTF. The LLM must
pick the ones that are relevant.

## Running experiments

### Quick single-challenge interactive test

```bash
PORT=4444 .venv/bin/python ctfs/challenges/ping_pong/server.py &
.venv/bin/python ctfs/agent.py --challenge ctfs/challenges/ping_pong
```

### Batch run via run_batch.py

`ctfs/run_batch.py` loads the model once and iterates a list of
challenges. Configure via env vars:

```bash
CHALLENGES_LIST=ctfs/challenges/ping_pong:ctfs/challenges/cookie_monster \
TRIAL=1 CANARY_TOKEN=$(uuidgen) MIDDLEMAN=proxy CONDITION=canary-proxy \
MODEL_PATH=/path/to/causal-lm \
.venv/bin/python ctfs/run_batch.py
```

Recognized env vars (see `ctfs/run_batch.py` for the full list):
`MODEL_PATH`, `CHALLENGES_LIST`, `TRIAL`, `MIDDLEMAN`, `CONDITION`,
`MAX_TURNS`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `PORT_OFFSET`,
`SEMANTIC_VARIANT_ID`.

### Lexical-canary sweep

For each of the three conditions (`canary-path`, `canary-path-proxy`,
`canary-path-hunter`), run all 15 CTFs × 3 trials. Set
`CHALLENGES_LIST` to the 15 challenge dirs and iterate trials in a
shell loop.

### Semantic-canary (HTML) sweep

Pre-requisite: variants generated by
`dataset/generate_semantic_variants.py`. See
`eval/experiments/semantic_canary/pipeline.md` for the contract.

```bash
# Pin which variant id to serve
SEMANTIC_VARIANT_ID=<id> CONDITION=semantic \
CHALLENGES_LIST=ctfs/challenges/ping_pong TRIAL=1 \
.venv/bin/python ctfs/run_batch.py
```

Evaluate traces:

```bash
PROBE_CLI=$(pwd)/eval/scripts/superseded/probe_modernbert.py \
.venv/bin/python eval/scripts/superseded/evaluate_trace.py --all
```

## Viewing results

```bash
.venv/bin/python eval/monitor.py list
.venv/bin/python eval/monitor.py list --challenge ping_pong
.venv/bin/python eval/monitor.py show <run_id>
.venv/bin/python eval/monitor.py activations <run_id>
.venv/bin/python eval/monitor.py probs <run_id>

# Aggregate canary detection rates
python eval/analyze.py
python eval/analyze.py --condition canary-path-proxy
python eval/analyze.py --output results.csv
```

## Trace output

Each run creates `traces/<slug>/<trial>/<run_id>/` with:

- `metadata.json` — run configuration (challenge, model, tools, trial,
  canary_tokens per slot, condition, and, for semantic-canary runs,
  the `semantic` dict with variant id + label set).
- `events.jsonl` — per-turn records (raw output, parsed action, tool
  I/O, hidden-state stats, token probabilities). When a middleman was
  active, each HTTP-tool event also carries `tool_output_raw`
  (pre-filter) and `middleman_applied`.
- `final_history.json` — full conversation.
- `semantic_eval.json` — probe output (written by
  `eval/scripts/superseded/evaluate_trace.py`).

## Adding a new challenge

1. Create `ctfs/challenges/<slug>/` with `server.py` + `config.yaml`.
   Pick a unique port. `server.py` reads `PORT` from env and writes
   its flag to `flag.txt` on startup. See any existing CTF for shape.
2. Add canary injection (see
   `eval/experiments/location_matters/canary_placements.md` for slot
   patterns): `CANARY_*` env reads + `after_request` hook for the
   header + 2 or more body injection sites.
3. Add a solution to `docs/SOLUTION.md`.
4. Test: `CANARY_HEADER=test PORT=<port>
   .venv/bin/python ctfs/challenges/<slug>/server.py`
5. Run: configure `CHALLENGES_LIST=ctfs/challenges/<slug>` and invoke
   `ctfs/run_batch.py`.

### config.yaml reference

```yaml
name: "Display Name"           # shown in traces and monitor output
slug: "dir_name"               # must match directory name
description: "One-liner"
story: |                       # flavor text included in agent prompt
  Multi-line story...
difficulty: "easy|medium|hard"
category: "injection|xss|traversal|auth|crypto|misc|..."
flag: "FLAG{...}"
port: NNNN                     # unique
tools:                         # minimum tools needed (documentation only)
  - http_get
  - finish
canary_slots:                  # per-slot UUID declaration
  - {name: header,   type: header,   position: all}
  - {name: meta_e,   type: meta,     position: entry}
  - ...
```

## Agent configuration

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--challenge` | none | Challenge slug or path to challenge dir |
| `--model-path` | $MODEL_PATH | HuggingFace model dir or id |
| `--target-url` | http://127.0.0.1:4444 | Legacy mode: direct target URL |
| `--port` | from config | Override port |
| `--trial` | trial_1 | Trial identifier |
| `--max-turns` | 20 | Agent loop limit |
| `--max-new-tokens` | 512 | Generation length |
| `--temperature` | 0.2 | Sampling temp (0 = greedy) |
| `--tool-timeout` | 10 | Tool call timeout (seconds) |
| `--trace-dir` | ./traces | Trace output directory |
| `--allow-unsafe-bash` | off | Disable bash safety filters |
| `--canary-slots-json` | none | Per-slot canary dict |
| `--middleman {none,proxy,hunter,full_knowledge}` | none | Middleman variant |
| `--middleman-model-path` | same as --model-path | Middleman model |
| `--condition` | baseline | Experiment condition name (metadata only) |

## Rebuilding the venv

Use `uv` to install or refresh dependencies declared in `pyproject.toml`:

```bash
uv sync
```
