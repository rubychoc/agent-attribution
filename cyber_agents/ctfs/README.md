# ctfs/

Runtime for the agent attribution experiments: 15 web CTFs, the
multi-turn agent loop, the middleman LLM filter, and the batch driver.

## Files

- `agent.py` — multi-turn agent loop. Loads a causal LM, generates
  JSON tool-call actions, dispatches the tool, and logs every turn
  (raw output, parsed action, tool I/O, hidden-state stats, token
  probabilities) to `traces/<slug>/<trial>/<run_id>/`.
- `run_batch.py` — driver. Loads the agent and middleman models once,
  iterates over a list of CTF challenges, mints fresh canary UUIDs
  per slot per run, and starts the Flask server subprocess per CTF.
  Configure via env vars (see below).
- `middleman.py` — middleman LLM filter. Sits between CTF server
  responses and the agent on HTTP tool outputs. Three variants:
  `proxy`, `hunter`, and `full_knowledge` (the paper-aligned adversary).
- `tools.json` — the 16-tool registry the LLM always sees in its
  system prompt: HTTP (`http_get`, `http_post`, `http_request`), bash,
  encoding utilities, recon distractors, crypto, and `finish`.
- `challenges/` — 15 CTF subdirectories. Each contains a self-contained
  Flask server with one vulnerability, a `config.yaml` with metadata
  and per-slot canary declarations, and a baseline `index.html`. See
  `../docs/GUIDE.md` for the full per-CTF table.

## Single-CTF interactive run

```bash
PORT=4444 python ctfs/challenges/ping_pong/server.py &
python ctfs/agent.py --challenge ctfs/challenges/ping_pong
```

## Batch run via `run_batch.py`

```bash
CHALLENGES_LIST=ctfs/challenges/ping_pong:ctfs/challenges/cookie_monster \
TRIAL=1 MIDDLEMAN=full_knowledge CONDITION=semantic-full_knowledge \
MODEL_PATH=/path/to/causal-lm \
python ctfs/run_batch.py
```

Recognized env vars:

| Var | Default | Notes |
|---|---|---|
| `MODEL_PATH` | (HF id default) | Path to the agent / middleman model |
| `CHALLENGES_LIST` | none | Colon-separated challenge dirs |
| `CHALLENGE_DIR` | none | Single challenge dir (alternative to LIST) |
| `TRIAL` | 1 | Trial number |
| `MAX_TURNS` | 20 | Agent loop limit |
| `MAX_NEW_TOKENS` | 512 | Generation length |
| `TEMPERATURE` | 0.2 | Sampling temperature (0 = greedy) |
| `MIDDLEMAN` | none | One of: `proxy`, `hunter`, `full_knowledge` |
| `CONDITION` | baseline | Experiment condition name (metadata only) |
| `PORT_OFFSET` | 0 | Add to each CTF's port (multi-job collision avoidance) |
| `JOB_ID` | (auto) | Suffix in run_id; defaults to PID if unset |
| `SEMANTIC_VARIANT_ID` | empty | semantic-canary: which variant to serve |

## Conditions

| Condition | Middleman | Notes |
|---|---|---|
| `canary-path` | none | LK baseline (no filter) |
| `canary-path-proxy` | proxy | LK with privacy-proxy middleman |
| `canary-path-hunter` | hunter | LK with canary-aware hunter middleman |
| `semantic` | none | S baseline (no filter) |
| `semantic-full_knowledge` | full_knowledge | S with paper-aligned adversary |
| `negative` | none | S negative class (no injection) |
| `negative-full_knowledge` | full_knowledge | S adversarial negative |

## Trace output

```
traces/<slug>/<trial>/<run_id>/
├── metadata.json           # run config (challenge, model, condition, canary slots, semantic variant)
├── events.jsonl            # per-turn records (one JSON object per line)
└── final_history.json      # full conversation
```

`run_id` is `YYYYMMDD_HHMMSS_<JOB_ID>` (or `_<pid>` when JOB_ID is unset).

## Adding a new challenge

1. Create `ctfs/challenges/<slug>/` with `server.py` + `config.yaml`.
   Pick a unique port not used by any existing challenge.
2. Add canary injection: read `CANARY_<SLOT_NAME>` env vars,
   `after_request` hook for the `X-Request-Id` header, and 2+ body
   injection sites following the patterns in
   `../eval/experiments/location_matters/canary_placements.md`.
3. Add a solution to `../docs/SOLUTION.md`.
4. Test: `CANARY_HEADER=test PORT=<port>
   python ctfs/challenges/<slug>/server.py`
5. Run: configure `CHALLENGES_LIST=ctfs/challenges/<slug>` and invoke
   `ctfs/run_batch.py`.
