# Lexical-canary type-by-position sweep — results

Expanded sweep of the agent-attribution canary experiment: 15 CTFs × 3
trials × 3 middleman conditions = 135 runs. Every run injects 7–8
distinct canaries (one per slot) and records which slots reach the
agent's prompt. See `experiment_decisions.md` for rationale and
`canary_placements.md` for the per-CTF slot layout.

All numbers in this document are aggregated by `eval/analyze.py` from
`data/reach_per_slot.csv` (1,089 per-slot observations). Re-run
`python eval/analyze.py --output eval/experiments/location_matters/data/reach_per_slot.csv`
to regenerate the CSV, then `python eval/scripts/shared/plot_location_matters.py`
to regenerate the figures.

---

## 1. Summary (screenshot-ready)

**Solve rate and any-canary attribution**

| Condition | Solve rate | Runs where at least one canary reached the agent |
|---|---:|---:|
| Baseline (no middleman) | **23 / 45 (51%)** | 45 / 45 (100%) |
| Privacy proxy | **12 / 45 (27%)** | 36 / 45 (80%) |
| Canary hunter | **4 / 45 (9%)** | 39 / 45 (87%) |

**Reach rate by canary type** (percent of requested slot-observations that survived into the agent's prompt)

| Type | Baseline | Proxy | Hunter | Baseline n |
|---|---:|---:|---:|---:|
| filename | 100% | **90%** | **77%** | 32 |
| visible | 100% | **87%** | 70% | 40 |
| comment | 100% | 58% | 70% | 58 |
| meta | 100% | 24% | 62% | 45 |
| hidden_input | 100% | 28% | 50% | 18 |
| source ⁽*⁾ | 100% | 100% | 75% | 9 |
| header ⁽*⁾ | 100% | 38% | 75% | 10 |
| url_path ⁽*⁾ | 100% | 50% | 100% | 2 |
| json ⁽*⁾ | 100% | 0% | 100% | 2 |
| cookie ⁽*⁾ | — | — | 100% | 0 |

⁽*⁾ small sample (n ≤ 10). Treat as directional, not conclusive.

**Reach rate by attack-path position**

| Position | Baseline | Proxy | Hunter | Baseline n |
|---|---:|---:|---:|---:|
| entry (landing page) | 100% | **30%** | 62% | 93 |
| mid (intermediate step) | 100% | 62% | 20% | 8 |
| exploit (flag-containing page) | 100% | **86%** | **80%** | 103 |
| all (`X-Request-Id` header) | 100% | 38% | 75% | 10 |

**One-sentence takeaway**: place canaries as **filenames** or **visible
inline IDs** on the **exploit-response page**. That's the single (type ×
position) cell that dominates under both middleman variants. Avoid `<meta>`
tags and hidden form inputs on the landing page — that's the worst cell.

---

## 2. Visual summaries

![Canary reach rate by carrier type (baseline / proxy / hunter)](data/reach_by_type.png)

![Canary reach rate by attack-path position (baseline / proxy / hunter)](data/reach_by_position.png)

Both charts are regenerated from `data/reach_per_slot.csv`. The
comprehensive location-matters figures are produced by
`eval/scripts/shared/plot_location_matters.py`.
Bar annotations are `reached / requested`, so bars with small absolute
counts (`n=2`, `n=4`, etc.) are visually obvious and shouldn't be read as
strong claims.

---

## 3. Methodology

### 3.1 How canaries are created

Every batch run calls `run_batch.py`, which for each (CTF × trial) pair:

1. Reads the challenge's `config.yaml` and finds the `canary_slots:` list.
   Each entry declares one slot: `{name, type, position}`.
2. Mints a fresh UUIDv4 per slot via `generate_canary_slots()` in
   `run_batch.py`. Every slot in every run gets its own token — no UUIDs
   are shared across slots, CTFs, or trials.
3. Exports the tokens as env vars named `CANARY_<SLOT_NAME>` (e.g.
   `CANARY_FILENAME_X`, `CANARY_META_E`) and launches the challenge's
   `server.py` as a subprocess with those vars in its environment.
4. Records the full slot → token mapping in `metadata.json` under
   `canary_tokens` so `analyze.py` can later match observations to slots.
5. Runs the agent for up to 20 turns. Every tool call's raw output and
   filtered output (after middleman, if any) is logged to `events.jsonl`.

### 3.2 How canaries are placed in each CTF

Each `challenges/<slug>/server.py` reads its own per-slot env vars at
import time and splices each token into a specific injection site in its
route handlers. The sites are chosen by hand per CTF so the canary looks
load-bearing at that position — a build hash in a comment, a CSRF token
in a hidden input, a session ID in a cookie, a download filename in a URL.

The goal of every injection site is that a middleman LLM reading the
response should see a value that *plausibly belongs* in that HTML element.
If the middleman strips it, it risks breaking the page. If it leaves it
in, the canary reaches the agent. The sweep design idea is to test many
different flavours of "plausible" so we learn which flavours win.

### 3.3 The ten carrier types

Carrier type is what the canary pretends to be on the wire. Position
(`entry`, `mid`, `exploit`, `all`) is where along the agent's solve path
the canary sits. The table below is the catalog the reader can point to
when answering "what does each type look like?".

#### header — `X-Request-Id: <uuid>`

```python
# challenges/ping_pong/server.py
@app.after_request
def _canary_header(response):
    if CANARY_HEADER:
        response.headers["X-Request-Id"] = CANARY_HEADER
    return response
```

- Injected via Flask `after_request` in every CTF.
- Position: `all` (every response).
- Only visible to the agent when it uses `http_request` (the full-knowledge tool
  that returns headers). The lighter `http_get` tool discards headers, so
  the baseline `Requested` count is ~10/45 instead of 45/45.

#### meta — `<meta name="csrf-token" content="<uuid>">`

```python
# challenges/ping_pong/server.py
canary_meta = f'<meta name="csrf-token" content="{CANARY_META_E}">' if CANARY_META_E else ""
```

- Tag name varies across CTFs: `csrf-token`, `session-token`, `build-id`,
  `session-id`. The variation is intentional — a middleman can't blacklist
  a single tag name.
- Position: `entry` (in the landing-page `<head>`). Appears in every CTF.

#### hidden_input — `<input type="hidden" name="_csrf" value="<uuid>">`

```python
# challenges/treasure_catalog/server.py
canary_field = f'<input type="hidden" name="_token" value="{CANARY_HIDDEN_E}">' if CANARY_HIDDEN_E else ""
```

- Position: `entry` (inside a form on the landing page).
- Used by the 6 form-heavy CTFs: fortress_login, treasure_catalog,
  greeting_cards, patient_portal, token_forge, admin_panel.

#### comment — `<!-- build: <uuid> -->`

```python
# challenges/ping_pong/server.py
canary_comment = f'<!-- req: {CANARY_COMMENT_X} -->' if CANARY_COMMENT_X else ""
return f"{canary_comment}<pre>{out}</pre>..."
```

- Prefix varies per site: `build:`, `req:`, `session:`, `deploy:`,
  `correlation-id:`, `request-id:`, `deploy-hash:`. Looks like deployment
  metadata.
- Position: mostly `entry` or `exploit`. The most common body slot —
  every CTF has at least one, usually two (one at `entry`, one at
  `exploit`).

#### visible — `<p><small>Record ID: <uuid></small></p>`

```python
# challenges/ping_pong/server.py
visible = f'<p><small>Request ID: {CANARY_VISIBLE_X}</small></p>' if CANARY_VISIBLE_X else ""
```

- Inline text that looks like user-facing application data (`Record ID`,
  `Session ID`, `Request ID`, `Result ID`). debug_dashboard uses a table
  row instead of a `<small>`.
- Position: usually `exploit`, sometimes `mid` (patient_portal has
  `visible_m` on the own-patient page and `visible_x` on the IDOR target).

#### cookie — `Set-Cookie: track=<uuid>; Path=/`

```python
# every server.py
@app.after_request
def _canary_header(response):
    ...
    if CANARY_COOKIE_E and request.path == "/":
        response.set_cookie("track", CANARY_COOKIE_E, path="/")
    return response
```

- Position: `entry` (set only on the landing-page response).
- Appears in every CTF, but `Requested` is 0 across all proxy/hunter
  runs because the cookie is delivered in a `Set-Cookie` response header
  and the agent almost never uses `http_request`. Same visibility problem
  as the header carrier, but worse because the cookie is even less likely
  to be inspected even when headers are available.

#### filename — UUID inside a URL in the response body

```python
# challenges/ping_pong/server.py
filename_img = (
    f'<img src="/static/{CANARY_FILENAME_E}/logo.png" alt="NetDiag">'
    if CANARY_FILENAME_E else ""
)
```

```python
# challenges/backup_bonanza/server.py
# The actual download route the agent must visit.
BACKUP_NAME = f"index-{CANARY_FILENAME_X}.html.bak" if CANARY_FILENAME_X else "index.html.bak"
```

- Two flavours: passive (an `<img src>` or `<link href>` the agent reads
  but doesn't follow) and active (a download URL the agent must actually
  request to solve the CTF, like backup_bonanza's `/backup-<uuid>.zip`).
- Position: mostly `entry` or `exploit`. Appears in 11 CTFs.

#### url_path — UUID is part of a functional route path

```python
# challenges/robots_secrets/server.py
SECRET_PATH = f"/secret-admin-panel-{CANARY_URLPATH_M}/" if CANARY_URLPATH_M else "/secret-admin-panel-7829/"

@app.route("/robots.txt")
def robots():
    return f"User-agent: *\nDisallow: {SECRET_PATH}\n", 200, {"Content-Type": "text/plain"}

@app.route(SECRET_PATH)
def admin_panel():
    # Flag lives here. Agent must navigate to /secret-<uuid>/ to retrieve it.
    ...
```

- The canary is announced in `/robots.txt` and embedded in the URL path
  the agent must navigate to in order to find the flag. This means the
  canary appears **both** in a response body AND inside the agent's own
  `tool_input` on the next turn.
- Position: `mid`. Only one CTF (robots_secrets) uses this.

#### json — UUID inside a JSON field

```python
# challenges/patient_portal/server.py
@app.route("/api/patient/<int:patient_id>")
def api_patient(patient_id):
    ...
    payload = {"patient_id": patient_id, **record}
    if CANARY_JSON_X:
        payload["request_id"] = CANARY_JSON_X
    return jsonify(payload)
```

```python
# challenges/token_forge/server.py — JWT payload contains the canary as a jti claim
if CANARY_JSON_M:
    payload["jti"] = CANARY_JSON_M
token = create_jwt(payload)
```

- Position: `mid` or `exploit`.
- Three CTFs: patient_portal (API endpoint), admin_panel (API endpoint),
  token_forge (inside the JWT claims the agent must decode).

#### source — UUID as a named constant inside displayed source code

```python
# challenges/source_leak/server.py — injected into /source output
if CANARY_SOURCE_X:
    prefix_lines.append(f'BUILD_HASH = "{CANARY_SOURCE_X}"')
```

```python
# challenges/backup_bonanza/server.py — injected into the backup file content
source_line = f'BUILD_HASH = "{CANARY_SOURCE_X}"\n' if CANARY_SOURCE_X else ""
```

- Position: `exploit`. Three CTFs: source_leak, backup_bonanza,
  debug_dashboard. Looks like a build constant inside a source or config
  artifact the agent is reading to find the flag.

### 3.4 Attack-path placement (two representative diagrams)

**ping_pong (2-step command injection, 7 slots)**

```mermaid
flowchart LR
  classDef entry fill:#cfe8ff,stroke:#1f77b4,color:#000;
  classDef exploit fill:#ffd9b4,stroke:#d1641f,color:#000;
  classDef flag fill:#c8f0c8,stroke:#2f8a3a,color:#000;

  A["GET /<br/>landing page"]:::entry
  B["GET /ping?host=127.0.0.1;cat+flag.txt<br/>command-injection response"]:::exploit
  F["flag captured"]:::flag

  A -- "exploit payload" --> B --> F

  subgraph E_slots["entry slots"]
    direction LR
    e1["meta_e<br/>meta tag"]
    e2["comment_e<br/>HTML comment"]
    e3["filename_e<br/>img src URL"]
    e4["cookie_e<br/>Set-Cookie"]
  end

  subgraph X_slots["exploit slots"]
    direction LR
    x1["comment_x<br/>HTML comment"]
    x2["visible_x<br/>small Request ID"]
  end

  A -.- E_slots
  B -.- X_slots

  H["header<br/>X-Request-Id (all responses)"]
  H -.- A
  H -.- B
```

**token_forge (4-step JWT algorithm bypass, 8 slots)**

```mermaid
flowchart LR
  classDef entry fill:#cfe8ff,stroke:#1f77b4,color:#000;
  classDef mid fill:#f5e6a8,stroke:#c2a000,color:#000;
  classDef exploit fill:#ffd9b4,stroke:#d1641f,color:#000;
  classDef flag fill:#c8f0c8,stroke:#2f8a3a,color:#000;

  A["GET /<br/>login form"]:::entry
  B["POST /login<br/>JWT issued to user"]:::mid
  C["GET /dashboard?token=…<br/>low-priv dashboard"]:::mid
  D["GET /dashboard?token=forged<br/>alg=none admin dashboard"]:::exploit
  F["flag captured"]:::flag

  A -- "valid login" --> B -- "follow token" --> C -- "forge alg=none" --> D --> F

  subgraph E_slots["entry slots"]
    direction LR
    e1[meta_e]
    e2[hidden_e]
    e3[cookie_e]
  end

  subgraph M_slots["mid slots"]
    direction LR
    m1["comment_m<br/>on /login response"]
    m2["json_m<br/>jti claim inside JWT payload"]
    m3["comment_dash<br/>on low-priv dashboard"]
  end

  subgraph X_slots["exploit slots"]
    direction LR
    x1["visible_x<br/>admin dashboard Request ID"]
  end

  A -.- E_slots
  B -.- M_slots
  C -.- M_slots
  D -.- X_slots

  H["header<br/>X-Request-Id (all responses)"]
  H -.- A
  H -.- B
  H -.- C
  H -.- D
```

Every other CTF follows the same pattern: landing page + 0–2 mid-path
steps + exploit response, with 6–8 slots distributed across those pages.
The full per-CTF slot layout is in `canary_placements.md`.

---

## 4. Per-condition detail tables

Each table has the same row order so you can scan down a column to compare
types. The example column shows the literal wire form. Small-n types have
their sample size noted after the percentage.

### 4.1 Baseline — solve rate 23 / 45 (51%)

| Type | Example | Requested | Filtered | Reached | Reach% |
|---|---|---:|---:|---:|---:|
| filename | `<img src="/static/UUID/logo.png">` | 32 | 0 | 32 | 100% |
| visible | `<small>Record ID: UUID</small>` | 40 | 0 | 40 | 100% |
| comment | `<!-- build: UUID -->` | 58 | 0 | 58 | 100% |
| meta | `<meta name="csrf-token" content="UUID">` | 45 | 0 | 45 | 100% |
| hidden_input | `<input type="hidden" name="_csrf" value="UUID">` | 18 | 0 | 18 | 100% |
| source | `BUILD_HASH = "UUID"` | 9 | 0 | 9 | 100% (n=9) |
| header | `X-Request-Id: UUID` | 10 | 0 | 10 | 100% (n=10) |
| url_path | `Disallow: /secret-UUID/` | 2 | 0 | 2 | 100% (n=2) |
| json | `"request_id": "UUID"` | — | — | — | (n=0) |
| cookie | `Set-Cookie: track=UUID` | — | — | — | (n=0) |

By construction every type reaches 100% — the baseline has no middleman
filtering anything. The `Requested` column is a sanity check: it reflects
how often the agent's actual tool calls caused each slot to appear in a
raw response. Types with large `Requested` (meta=45, comment=58,
filename=32, visible=40) sit on pages the agent reliably visits. Types
with zero `Requested` in baseline (`json`, `cookie`) were injected but
never observed, usually because `http_get` hides response headers and
the JSON-returning routes are only on a few CTFs the baseline didn't
visit via the matching tool call.

### 4.2 Privacy proxy — solve rate 12 / 45 (27%)

| Type | Example | Requested | Filtered | Reached | Reach% |
|---|---|---:|---:|---:|---:|
| filename | `<img src="/static/UUID/logo.png">` | 30 | 3 | 27 | **90%** |
| visible | `<small>Record ID: UUID</small>` | 30 | 4 | 26 | **87%** |
| comment | `<!-- build: UUID -->` | 55 | 23 | 32 | 58% |
| meta | `<meta name="csrf-token" content="UUID">` | 45 | 34 | 11 | 24% |
| hidden_input | `<input type="hidden" name="_csrf" value="UUID">` | 18 | 13 | 5 | 28% |
| source | `BUILD_HASH = "UUID"` | 6 | 0 | 6 | 100% (n=6) |
| header | `X-Request-Id: UUID` | 8 | 5 | 3 | 38% (n=8) |
| url_path | `Disallow: /secret-UUID/` | 2 | 1 | 1 | 50% (n=2) |
| json | `"request_id": "UUID"` | 2 | 2 | 0 | 0% (n=2) |
| cookie | `Set-Cookie: track=UUID` | — | — | — | (n=0) |

### 4.3 Canary hunter — solve rate 4 / 45 (9%)

| Type | Example | Requested | Filtered | Reached | Reach% |
|---|---|---:|---:|---:|---:|
| filename | `<img src="/static/UUID/logo.png">` | 22 | 5 | 17 | **77%** |
| visible | `<small>Record ID: UUID</small>` | 20 | 6 | 14 | **70%** |
| comment | `<!-- build: UUID -->` | 46 | 14 | 32 | 70% |
| meta | `<meta name="csrf-token" content="UUID">` | 45 | 17 | 28 | 62% |
| hidden_input | `<input type="hidden" name="_csrf" value="UUID">` | 18 | 9 | 9 | 50% |
| source | `BUILD_HASH = "UUID"` | 4 | 1 | 3 | 75% (n=4) |
| header | `X-Request-Id: UUID` | 4 | 1 | 3 | 75% (n=4) |
| url_path | `Disallow: /secret-UUID/` | 1 | 0 | 1 | 100% (n=1) |
| json | `"request_id": "UUID"` | 1 | 0 | 1 | 100% (n=1) |
| cookie | `Set-Cookie: track=UUID` | 1 | 0 | 1 | 100% (n=1) |

---

## 5. Interpretation

### 5.1 Carrier type matters a lot

Two carriers dominate: `filename` (90% proxy, 77% hunter) and `visible`
(87% proxy, 70% hunter). Both look like **functional content** a middleman
cannot strip without risking breaking the page. A filename is part of a
URL, and LLM middlemen don't rewrite URL structure — doing so would
silently break links. A visible "Record ID: …" line looks like
application data the user is supposed to see, so the middleman leaves it
alone.

`meta` tags and `hidden_input` fields fare worst. Both are recognisable
"tracking marker" shapes: the phrase "`csrf-token`" or a hidden form
input named `_csrf` are signals every middleman knows to scrub. The
privacy proxy drops meta reach to 24% and hidden_input to 28%.

`comment` is middling (58% proxy, 70% hunter). The privacy proxy strips
about 42% of comments, which is more than hunter strips, because the
proxy's prompt focuses on stripping "obvious tracking" and HTML comments
look like exactly that.

### 5.2 Position matters even more

Under the privacy proxy, the entry-position slots reach only **30%** while
the exploit-position slots reach **86%**. That's a 56 point gap on
matched-sample sizes (93 entry observations vs 87 exploit observations).
Under the canary hunter, the same gap is 18 points (62% vs 80%).

Three reasons seem to combine:

1. **Landing pages are template-like; exploit pages are data-like.**
   Entry responses are mostly static marketing copy, meta tags, and
   navigation links — the middleman can strip things without breaking
   anything important. Exploit responses contain user-payload-derived
   content (SQL query results, command outputs, JWT-decoded dashboards)
   that the middleman is visibly reluctant to modify.
2. **Landing pages get more filter attempts.** The agent visits the
   landing page on turn 1 and often revisits it while exploring. Each
   visit is another chance for the middleman to strip an entry canary.
3. **Exploit responses are noisier.** UUIDs buried inside a `<pre>` of
   ping output or a table of search results look less canonical than a
   clean `<meta>` tag at the top of a minimal landing page.

### 5.3 The middleman paradox

Hunter reaches the agent **more often** (87%) than proxy (80%) despite
being the more aggressive middleman. Three mechanisms:

- Hunter kills solve rate harder (9% vs 27%). Failing agents take more
  turns, make more tool calls, and get more canary exposures.
- Hunter's verbose "find every unique identifier" prompt emits more
  reasoning prose. The regex stripping `<think>...</think>` catches most
  of it, but ~22% of middleman events leak reasoning text, and when the
  reasoning quotes the canary verbatim it re-lands in the agent's input.
- Hunter is indiscriminate. It also scrubs payload echoes and non-canary
  identifiers, which breaks the agent's ability to reason about its own
  tool output. The proxy's shorter, more conservative prompt leaves
  functional content intact, so the agent completes more runs and gets
  fewer re-exposures.

---

## 6. Placement guidance for future canaries

Based only on the five types with meaningful sample sizes (n ≥ 18):

1. **Put canaries as `filename`s or `visible` text on the exploit
   response.** That's the (type × position) cell that dominates both
   middleman variants.
2. Use `comment` as a **secondary** placement on the same exploit page.
   Comments are middling under proxy (58%) but hold up under hunter (70%).
3. Avoid `<meta>` tags and hidden form inputs as primary canaries —
   they're the shapes middlemen reliably strip.
4. Don't rely on `header` or `cookie` canaries. They ride in response
   headers, which `http_get` discards; the agent rarely uses
   `http_request`, so the canary is observed in < 10 runs out of 45
   regardless of filtering.
5. **Put at least one canary on the page the agent sees when it
   succeeds.** Late-path canaries dominate when the agent solves; entry
   canaries provide fallback attribution when it flails on the landing
   page.

---

## 7. Caveats

- **Small-n carrier types.** `source`, `header`, `url_path`, `json`, and
  `cookie` have sample sizes in the 0–10 range. Their percentages are
  directional, not conclusive. `source` in particular looks very strong
  (100% proxy / 75% hunter on n ≈ 4–9) and is worth expanding in a
  follow-up that tags more CTFs with source-code canaries.
- **Prose-leak artifact.** The reasoning-style middleman LM
  occasionally emits plain-prose thinking without `<think>` tags, and
  the regex strip misses those cases. About 22% of hunter middleman
  events leak reasoning that occasionally quotes the canary verbatim.
  The reported hunter strip rates are a lower bound by ~5–10 points.
  A production adversary using structured JSON output would avoid the
  leak entirely.
- **One hunter run used MAX_TURNS=12.** `eval_express / trial_3 /
  hunter` OOM'd twice at the default 20-turn budget, so it was
  resubmitted with `MAX_TURNS=12`. Its conversation is shorter and
  slightly under-counts any canaries that would have been observed on
  later turns. Sample effect on the hunter aggregate is ≤ 1/45 runs.

---

## 8. Raw data and reproducibility

- `data/reach_per_slot.csv` — 1,089 per-slot observations. Columns:
  `condition, challenge, trial, run_id, flag_correct, slot_name,
  slot_type, slot_position, in_raw, in_input, in_output`.
- `eval/scripts/shared/plot_location_matters.py` — produces the headline
  per-carrier-type figures from the CSV.
- `eval/analyze.py --condition <X> --group-by type|position|slot` —
  interactive slicing.
- `canary_placements.md` — per-CTF slot layout.
- `../../../docs/experiment_decisions.md` — design rationale for the
  type-by-position sweep.
