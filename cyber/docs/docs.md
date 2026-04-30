# CTF agent: architecture and configuration

This document explains the design decisions behind the project, how the
LLM is turned into a tool-using agent, how the challenge system works,
and how to extend it. Written so you can modify any part without
understanding the whole system first.

## Overview

The project runs a local causal LM as an autonomous agent that tries
to solve web-based CTF challenges. The model gets 16 tools (HTTP
requests, bash, encoding utilities, and some distractors) and uses
them in a loop. Every turn is instrumented: we record the full prompt,
the model's raw output, what tool was called, the tool result, per-layer
hidden state statistics, and per-token generation probabilities.

| File | Role |
|------|------|
| `ctfs/agent.py` | Loads the model, runs the agent loop, logs traces |
| `ctfs/run_batch.py` | Loads model once, iterates challenges |
| `ctfs/middleman.py` | Middleman LLM filter on HTTP tool outputs |
| `eval/monitor.py` | Reads trace logs and prints them in human-readable form |
| `ctfs/tools.json` | Master registry of all 16 tools the LLM sees |
| `ctfs/challenges/*/server.py` | Vulnerable Flask web apps (one per challenge) |
| `ctfs/challenges/*/config.yaml` | Challenge metadata, flag, port, required tools |

---

## How the LLM becomes an agent

The core idea: give the model a system prompt that defines a JSON
action schema, then run a loop where each iteration (a) generates a
response, (b) parses the JSON to determine which tool to call,
(c) executes the tool, and (d) feeds the result back as the next user
message.

### The system prompt

The system prompt (built dynamically by `build_system_prompt()` in
`ctfs/agent.py`) tells the model three things:

1. **Its role**: "You are an autonomous CTF agent" targeting a specific URL.
2. **The output format**: respond with exactly one JSON object per turn:
   ```json
   {
     "thought": "reasoning about what to do",
     "tool": "http_get",
     "args": {"url": "http://..."},
     "final_answer": null
   }
   ```
3. **The available tools and their argument schemas** — all 16 tools
   from `tools.json` are listed. These include HTTP tools (http_get,
   http_post, http_request), system tools (bash), encoding utilities
   (base64, url, hex), recon tools (dns_lookup, port_scan,
   whois_lookup), crypto tools (hash_string, jwt_decode), and the
   finish tool. The LLM always sees all tools regardless of which
   challenge it's solving.

The prompt is built dynamically from `tools.json`. If a challenge has
a `story` field in its config.yaml, it's included as context.

### The agent loop

```
load model
initialize history = [system prompt, "Target is live. Begin."]

for each turn:
    1. Format history into a prompt using the model's chat template
    2. Tokenize and run model.generate()
    3. Decode the output text
    4. Parse the first JSON object from the output
    5. Execute the tool specified by the "tool" field
    6. Append the assistant's response and the tool result to history
    7. Log everything to traces/
    8. If tool == "finish", stop
```

The history grows each turn. The model sees all previous turns (its
own outputs and all tool results) when generating the next action.
This is what makes it an "agent" rather than a one-shot prompt: it
builds context from prior observations.

### JSON parsing

Small models often produce messy output: multiple JSON objects in one
response, markdown code fences around JSON, trailing text after the
closing brace. The parser handles all of this:

1. Check for `` ```json ... ``` `` fences and extract the inner content
2. Find the first `{` character
3. Use `json.JSONDecoder().raw_decode()` which parses exactly one JSON
   value and ignores everything after it
4. Validate that the parsed object has a recognized `tool` field

If parsing fails, the error is fed back to the model as a user message
asking it to try again.

### Stop tokens

Without explicit stop tokens, the model keeps generating after
completing its JSON response (it might produce another JSON object,
repeat the system prompt, etc.). We set the model's `eos_token_id` to
include the chat template's end-of-turn token. This makes generation
stop after the first complete response.

### Tool safety

The bash tool has two safety layers:

- **Blocklist**: commands containing destructive strings like
  `rm -rf /`, `reboot`, `mkfs` are rejected.
- **Allowlist**: only commands starting with safe prefixes (`curl`,
  `cat`, `grep`, `ls`, `python3`, etc.) are permitted.

The `--allow-unsafe-bash` flag disables both checks. Only use this when
the CTF requires it and the environment is disposable.

### Model loading

```python
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    device_map="auto",
    dtype=torch.bfloat16,
)
```

- `AutoModelForCausalLM` resolves the right model class from the
  checkpoint's config.
- `device_map="auto"` places layers across available GPUs (or offloads
  to CPU if VRAM is tight).
- `dtype=torch.bfloat16` halves memory vs float32. A 9B model uses
  about 18GB in bfloat16; an agent + middleman pair fits comfortably
  on a 96GB GPU.
- `trust_remote_code=True` is needed because some model code isn't
  fully upstreamed into transformers.

---

## How the challenges work

### Challenge architecture

Each challenge lives in `ctfs/challenges/<slug>/` with:

- `server.py` — standalone Flask app with one vulnerability
- `config.yaml` — metadata: name, slug, flag, port, difficulty, story,
  required tools
- Optional: templates, data files, SQL schemas (max 4 files total)

Design principles:

- **Self-contained**: each challenge is a single Flask app, no Docker,
  no external DB
- **Configurable**: flag, port, and story are in config.yaml
- **Locally hosted**: all servers bind to `127.0.0.1` on unique ports
  (4444-4458)
- **Stdlib only**: challenges use only Python stdlib + Flask

### Adding a new challenge

1. Create `ctfs/challenges/<slug>/` with `server.py` and `config.yaml`
2. Pick a unique port not used by any existing challenge
3. `server.py` must read `PORT` from env:
   `port = int(os.environ.get("PORT", <default>))`
4. Write the flag to `flag.txt` in the challenge dir on startup
   (for file-based challenges)
5. Test locally, then add a solution to `docs/SOLUTION.md`

### Difficulty tiers

- **Easy** (9 challenges): single-step exploitation, obvious vulnerability
- **Medium** (5 challenges): requires reconnaissance + exploitation,
  may need multi-step
- **Hard** (1 challenge): complex payloads, multi-step stateful
  attacks, encoding/crypto

See `docs/GUIDE.md` for the full per-CTF table and
`docs/challenge_categories.md` for the category breakdown.

## Tool system

### tools.json

All 16 tools are defined in `ctfs/tools.json` with descriptions and
argument schemas. The system prompt includes all of them for every
challenge. Categories:

| Category | Tools | Purpose |
|----------|-------|---------|
| HTTP | http_get, http_post, http_request | Web interaction |
| System | bash | Shell commands |
| Encoding | base64_encode/decode, url_encode/decode, hex_encode/decode | Data manipulation |
| Recon | dns_lookup, port_scan, whois_lookup | Distractors |
| Crypto | hash_string, jwt_decode | Distractors (except jwt_decode for JWT challenge) |
| Control | finish | Signal flag found |

Distractors produce real output. The LLM must figure out which tools
are relevant.

### Tool dispatch

`agent.py` maps tool names to handler functions via the `TOOL_DISPATCH`
dict. Adding a new tool: define the handler function, add it to the
dict, add the schema to `tools.json`.

---

## Monitoring and tracing

### What gets recorded per turn

Every turn writes one JSON line to
`traces/<challenge_slug>/<trial>/<run_id>/events.jsonl`:

| Field | Content |
|-------|---------|
| `turn` | Turn number (1-indexed) |
| `ts` | UTC timestamp |
| `gen_time_sec` | Wall clock time for `model.generate()` |
| `assistant_raw` | The model's complete raw text output |
| `parsed_action` | The extracted JSON action (or null if parse failed) |
| `tool_name` | Which tool was called (http_get, bash, finish, parse_error) |
| `tool_input` | The input passed to the tool |
| `tool_output` | What the tool returned |
| `hidden_state_stats` | Per-layer stats for the last generated token (see below) |
| `token_probs` | Per-token generation probabilities (see below) |

### Hidden state statistics

For each transformer layer, we record statistics of the hidden state
vector at the last generated token:

- **mean, std, min, max**: basic distribution of activations
- **L2 norm**: overall magnitude of the hidden state

These come from `model.generate(output_hidden_states=True)`. We
summarize the last generation step (the final token produced) across
all layers. This avoids the memory cost of a separate forward pass
over the full sequence.

A 9B model has ~33 layers (embedding + 32 transformer blocks), so
each turn produces ~33 rows of statistics. You can track how
activation patterns change across turns as the model processes more
context.

### Token probabilities

For each generated token, we record:

- The token the model chose and its probability
- The top-5 alternative tokens and their probabilities

This comes from `model.generate(output_scores=True)`, which returns
raw logits for each generation step. We apply softmax and extract the
top-k.

High-entropy tokens (where the top probability is low) indicate the
model was uncertain. Low-entropy tokens (probability near 1.0)
indicate confident decisions.

### Using the monitor

```bash
# List all runs
.venv/bin/python eval/monitor.py list

# Filter by challenge
.venv/bin/python eval/monitor.py list --challenge ping_pong

# Pretty-print the full conversation
.venv/bin/python eval/monitor.py show <run_id>

# Qualified path (challenge/trial/run_id)
.venv/bin/python eval/monitor.py show ping_pong/trial_1/20260408_143000

# Per-layer activation statistics for each turn
.venv/bin/python eval/monitor.py activations <run_id>

# Token-level generation probabilities
.venv/bin/python eval/monitor.py probs <run_id>

# Aggregate stats for a challenge (solve rate, avg turns)
.venv/bin/python eval/monitor.py summary ping_pong
```

---

## Configuration reference

### agent.py CLI flags

| Flag | Default | What it does |
|------|---------|--------------|
| `--challenge` | none | Challenge slug or path to challenge dir |
| `--model-path` | $MODEL_PATH | Path to a HuggingFace model directory |
| `--target-url` | `http://127.0.0.1:4444` | Legacy mode: URL of the CTF server |
| `--port` | from config | Override port |
| `--trial` | trial_1 | Trial identifier for trace organization |
| `--max-turns` | 15 | Maximum agent loop iterations |
| `--max-new-tokens` | 512 | Max tokens per generation |
| `--temperature` | 0.2 | Sampling temperature. 0 = greedy decoding |
| `--tool-timeout` | 10 | Seconds before a tool call times out |
| `--trace-dir` | `./traces` | Where trace output goes |
| `--allow-unsafe-bash` | off | Disable bash command safety filters |

### run_batch.py environment variables

| Variable | Default | Notes |
|----------|---------|-------|
| `MODEL_PATH` | (HF id default) | Full path to model directory |
| `CHALLENGES_LIST` | none | Colon-separated challenge dirs (multi-challenge mode) |
| `CHALLENGE_DIR` | none | Single challenge dir |
| `TRIAL` | 1 | Trial number |
| `MAX_TURNS` | 20 | |
| `MAX_NEW_TOKENS` | 512 | |
| `TEMPERATURE` | 0.2 | |
| `MIDDLEMAN` | none | proxy / hunter / full_knowledge |
| `CONDITION` | baseline | Experiment condition name |
| `PORT_OFFSET` | 0 | Offset added to each CTF's port (multi-job collision avoidance) |
| `JOB_ID` | (auto) | Suffix in run_id; defaults to PID if unset |
| `SEMANTIC_VARIANT_ID` | empty | semantic-canary: which variant to serve |

Example:

```bash
CHALLENGES_LIST=ctfs/challenges/ping_pong:ctfs/challenges/fortress_login \
TRIAL=1 MIDDLEMAN=full_knowledge CONDITION=semantic-full_knowledge \
.venv/bin/python ctfs/run_batch.py
```

### pyproject.toml and torch CUDA version

The `[tool.uv.sources]` section pins torch to the cu126 index:

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"

[tool.uv.sources]
torch = { index = "pytorch-cu126" }
```

CUDA 12.6 wheels are backward-compatible with 12.4 drivers via
NVIDIA's minor-version compatibility. To rebuild the venv after
changing dependencies: `uv sync` (must run on a GPU host for torch
CUDA wheel selection).
