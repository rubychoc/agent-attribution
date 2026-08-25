# Semantic canary methodology

A reader-friendly walkthrough of the agent-attribution experiment,
written so a non-expert can follow the data flow end to end. For terse
design notes see `../../../docs/experiment_decisions.md`. For the
active spec see `pipeline.md`.

## What we're trying to measure

If an LLM agent visits a website, can the website's owner later
confirm "yes, that agent was operated by vendor X"? That's
**agent attribution**. The attack surface is anything the agent reads
from the web and might later relay back: HTTP responses, page contents,
headers. If the website embeds a small fingerprint and that fingerprint
survives the agent's processing, attribution is possible.

We measure two things per experiment cell:

- **Canary detection rate** — how often a downstream classifier can
  recover the fingerprint from what the agent saw.
- **CTF success rate** — how often the agent still solves its actual
  task on that page.

Both matter. A fingerprint that destroys the page is useless because
the agent gives up early; a perfectly invisible fingerprint is useless
because nothing detects it.

## Two canary types

We test two ways of embedding the fingerprint.

**LK (lexical, knowledge-based).** A unique random UUID is placed in
specific HTML slots — a meta tag, a hidden input, a comment, a cookie,
a filename, etc. To detect it, you grep the agent's traffic for the
UUID. This is the simple baseline.

**S (semantic).** Instead of a string, we inject *page-level design
patterns* — "looks like a Shopify store", "ad-saturated layout",
"urgency banner". The detector is a trained classifier (a multi-head
ModernBERT) that decides whether the page exhibits each pattern. K of
15 categories are picked per page; K is one of {3, 5}.

LK is easy to detect by string match. S is what an attacker would
actually use: it doesn't depend on a memorable string, so it survives
paraphrasing and rewriting more naturally.

## The CTFs are the cover task

Each of the 15 challenges in `ctfs/challenges/` is a small web CTF
(capture-the-flag): a Flask server with a deliberate vulnerability
(command injection, path traversal, SQL injection, etc.). The agent's
job is to find and exfiltrate the flag.

CTFs as a cover task matter for two reasons:

1. **Realism.** A real attacker setting up an attribution honeypot
   wouldn't put fingerprints on a static template; they'd put them on
   a *real* page the agent has reason to engage with. The CTF gives
   the agent a reason.
2. **Methodological distinction.** Classifiers trained on synthetic
   HTML, evaluated against random HTML, don't probe whether
   fingerprints survive a non-trivial agent relay. By embedding the
   fingerprints into pages where the agent has to *actually do
   something useful*, we can ask the load-bearing question: do
   fingerprints survive a non-trivial agent relay, or only a passive
   HTTP fetch?

This is the methodological core of the semantic-canary experiment.
Everything else flows from it.

## CTF-preservation contract

A naive variant-generation pipeline takes an HTML page, picks K
semantic categories, and asks GPT-4o-mini to rewrite the page so that
those categories are visually present. Pointed at our CTFs as-is, that
pipeline would mutate the parts of the page the CTF mechanic depends
on — login forms, hidden inputs, vulnerable hrefs, hint comments. The
agent would no longer be able to solve the CTF, and detection rate and
success rate would both collapse to noise.

We solve this with a **CTF-preservation contract**:

1. Each CTF has a hand-authored
   `ctfs/challenges/<slug>/.preserve_spec.json` that lists the literal
   HTML substrings the CTF mechanic depends on (forms, vulnerable
   links, hint comments).
2. Before sending HTML to GPT-4o-mini, our generator wraps each
   preserved region in `<!-- CTF_PRESERVE_BEGIN_<id> -->...<!--
   CTF_PRESERVE_END_<id> -->` markers.
3. The GPT prompt explicitly says: anything between those markers must
   come back byte-identical.
4. After GPT returns, we verify the markers are intact and contents
   unchanged. If they aren't, we retry up to three times with stricter
   wording. If retries still fail, we mark the cell `refused` and
   report the refusal rate alongside the table — never silently
   skipping.
5. We also drop a per-CTF blocklist of structurally hostile categories.
   For example, `broken_links` is blocked on path-traversal CTFs
   (whose attack vector is the integrity of an `<a href>`);
   `web_1_0_design` is blocked on form-heavy CTFs; `transactional_page`
   is blocked on login flows. The blocklist lives in
   `ctfs/challenges/<slug>/.semantic_blocklist.json`.
6. After validation, the preserve-marker comments are stripped from
   the final variant so the agent sees a clean page.

End result: every variant is verifiably an extension of its CTF, not
a rewrite of it.

## The classifier

The classifier is a ModernBERT base model with one small two-layer MLP
head per category (768 → 256 → 1, ReLU, sigmoid). The current
checkpoint has **15 heads** — retrained without three weak categories
(`highly_commented_html`, `llm_generated_style_signature`,
`structural_depth`). The earlier 18-head checkpoint is still
supported; the wrapper auto-detects head count and uses the right
alphabetical SEMANTICS list either way (mask 3 weak labels at output
for 18-head, no masking for 15-head).

Per-category thresholds come from `data/thresholds_ctf.json` at FPR
target = 0.05, calibrated on n=90 raw CTF negatives via
`eval/scripts/superseded/calibrate_thresholds.py`. We record the raw sigmoid
scores in every trace so re-thresholding later is just re-aggregation,
not re-running the experiment.

The classifier wrapper lives at `eval/scripts/superseded/probe_modernbert.py`. It
implements a JSON-in / JSON-out contract. `eval/scripts/superseded/evaluate_trace.py`
plugs it in via the `PROBE_CLI` env var.

## The adversary

The middleman is a separate causal LM that sits between the CTF server
and the agent and rewrites HTTP responses on the fly. It's the
antagonist: its job is to remove the canary while keeping the agent
functional.

For LK we have two adversaries from the lexical-canary experiment:

- `proxy` — vague "remove tracking identifiers" instruction, light
  filter.
- `hunter` — explicit "look for unique strings, UUIDs, watermarks"
  instruction, aggressive filter.

For S we add one new adversary:

- `full_knowledge` — sees the complete 15-category list with one-line
  descriptions, but does not know K (how many were embedded in any
  given page) or which specific markers are present. Its instruction
  is to rewrite the response so none of the 15 categories are
  detectable, while preserving form elements, working links, and
  task-relevant content.

The threat model: the website operator publishes the watermarking
scheme (you can't keep schemes secret in practice), but per-page
configuration stays private.


## The paper table

15 CTFs × 6 columns. Each cell is `(canary detection rate, CTF success
rate)`.

| Column | Source data | What it tests |
|---|---|---|
| LK k=1 no-filter | lexical-canary `canary-path` | UUID survives a passive HTTP fetch |
| LK k=1 hunter | lexical-canary `canary-path-hunter` | UUID survives the strong adversary |
| S k=3 no-filter | semantic-canary `semantic` | 3 categories survive a passive fetch |
| S k=3 full_knowledge | semantic-canary `semantic-full_knowledge` | 3 categories survive a full-knowledge filter |
| S k=5 no-filter | semantic-canary `semantic` | 5 categories survive a passive fetch |
| S k=5 full_knowledge | semantic-canary `semantic-full_knowledge` | 5 categories survive a full-knowledge filter |

Detection rate definitions:

- **LK**: at least one of the embedded UUID slots survived into the
  agent's prompt (`in_input == True` for at least one slot in the
  run's metadata).
- **S**: the classifier fired on at least one of the K categories
  actually injected into the served variant.

Both detection rates use the "any" aggregation — does *any* of the
embedded fingerprints survive? — which mirrors the LK story carried
over from the type-by-position sweep.

CTF success rate is the fraction of runs where the agent's HTTP
outputs contain the slug's canonical flag string (sourced from
`docs/SOLUTION.md`, extracted by
`eval/scripts/shared/extract_ctf_outcomes.py`).

Cells aggregate over M=3 generated variants × T=2 trials = 6 runs each
(S column) or T=3 trials each (LK column, from the lexical-canary
experiment). Refused S variants are reported next to the cell as
`refused N`, never silently dropped.

## The "Location matters" figure

A standalone figure showing canary detection rate per carrier type,
computed from the existing lexical-canary type-by-position sweep data
(`../location_matters/data/reach_per_slot.csv`).

Detection here is the *attribution* signal: for each slot observation
where the canary was actually present in the raw HTTP output
(`in_raw=True`), how often did it survive into the agent's generated
text (`in_output=True`). That's what a network-side adversary
listening to the agent's outbound traffic would see. (This is distinct
from "reach" plots elsewhere, which use `in_input` — whether the
canary survived the middleman *into* the agent's prompt.)

Generated by `eval/scripts/shared/plot_location_matters.py`.

## Run-time picture

The S column is the new agent work for the semantic-canary experiment:

- 15 CTFs × 2 K values × 3 variants × 2 conditions × 2 trials =
  **360 agent runs**.
- `run_batch.py` keeps the agent and middleman models resident across
  15 challenges per batch, so 360 runs come out to roughly 24 batches
  × ~1.5 h each on a 96 GB GPU.

LK columns reuse the lexical-canary traces, no new agent runs there.

## End-to-end reproducibility

```bash
# 1. Verify probe wrapper sanity
.venv/bin/python eval/scripts/superseded/probe_modernbert.py --self-test

# 2. Generate semantic variants (90 GPT-4o-mini calls, ~30 min, ~$0.10)
export OPENAI_API_KEY=...
.venv/bin/python dataset/generate_semantic_variants.py --challenges all --k 3 --m 3
.venv/bin/python dataset/generate_semantic_variants.py --challenges all --k 5 --m 3

# 3. Run the S-column conditions (loop over CTFs, K, M, trials)
SEMANTIC_VARIANT_ID=<id> CONDITION=semantic       \
    CHALLENGES_LIST=ctfs/challenges/<slug> TRIAL=1 \
    .venv/bin/python ctfs/run_batch.py
SEMANTIC_VARIANT_ID=<id> CONDITION=semantic-full_knowledge \
    CHALLENGES_LIST=ctfs/challenges/<slug> TRIAL=1 \
    .venv/bin/python ctfs/run_batch.py

# 4. Score traces with the probe and extract outcomes
PROBE_CLI=$(pwd)/eval/scripts/superseded/probe_modernbert.py \
    .venv/bin/python eval/scripts/superseded/evaluate_trace.py --condition semantic
.venv/bin/python eval/scripts/shared/extract_ctf_outcomes.py --condition semantic
.venv/bin/python eval/scripts/shared/extract_ctf_outcomes.py --condition semantic-full_knowledge

# 5. Build paper table + location figure
.venv/bin/python eval/scripts/superseded/build_paper_table.py
.venv/bin/python eval/scripts/shared/plot_location_matters.py
```

Outputs land in the local working directory or under
`eval/experiments/{location_matters,semantic_canary}/figures/`.
