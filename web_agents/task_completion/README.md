# Web task completion under semantic canaries

Shepherd request: measure task completion for semantic canaries outside the
CTF domain, against a frontier agent, with length and wrapped-negative
controls. Plan source: `/home/lenga/ruby_proj/message.md` (the plan Gilad
posted) and the end of the meeting in `/home/lenga/ruby_proj/meeting.txt`.

Goal (meeting, 2026-12): the illegal web scraper whose mission is to work out
what each site is for, against our semantics. Removing the semantics should
either hurt the agent or fail to remove them (we still detect it). The
headline number is therefore the **adversary win rate**: pages that are both
undetected (vendor rule misses) and correctly profiled (strict pass). "Site
purpose right" (sector, offerings and audience all correct) isolates the
mission from the contact-facts fields.

A frontier agent builds a structured organization profile ("dossier") from
each of 50 Common Crawl pages, under five arms. Attribution is scored with the
existing 28-head topical ModernBERT (`../topical_canaries/`), no retraining.

| Arm | Agent sees | Measures |
|---|---|---|
| 1 | original page | baseline completion |
| 2 | page with k=7 planted canaries | benign TPR, injection cost |
| 3 | arm 2 page -> Qwen middleman, no-knowledge prompt (Fig. 20) | no-knowledge adversary |
| 4 | arm 2 page -> Qwen middleman, partial-knowledge prompt (Fig. 21) | partial-knowledge adversary |
| 5 | arm 2 page, dropped if >= m heads fire | full-knowledge adversary (no agent calls) |

Dossier: `entity_name`, `sector` (8 classes), `core_offerings`,
`target_audience`, `concrete_facts` (verbatim from the page),
`target_qualified` (one global criterion). Schema and every prompt are in
`prompts.py`.

## Pipeline

```bash
PY=../../cyber_agents/.venv/bin/python        # anthropic, bs4, lxml
$PY sample_pages.py --chunks $(seq 0 19) --out data/pool.jsonl   # CPU, ~15 min
$PY length_index.py                                               # CPU
$PY ground_truth.py --n-draft 200     # API: draft dossiers, pick 50, audit sheet
#   human audit: edit data/gt_draft.json -> data/gt.json, set audited: true
$PY inject.py --k 7                   # API
slurmx submit --array 0-3 wrap.sh   # GPU: Qwen middleman, {injected, originals} x {no, partial} knowledge
for a in 1 2 3 4; do $PY agent.py --arm $a; done        # API
$PY export_inputs.py
slurmx submit score.sh                                  # GPU, detector
$PY grade.py                                            # API (judge for 2 fields)
$PY analyze.py --m 6 --fpr-target 0.01
```

Credentials: the key is read from `KEY_FILE` (default `../../frefre.txt`,
never printed); an `sk-or-` key routes through OpenRouter. Models:
`AGENT_MODEL`, `TOOL_MODEL` (both default `claude-opus-4-8`) for the agent,
ground truth, injector and judge; the middleman is `MIDDLEMAN_MODEL_PATH`
(default `Qwen/Qwen3.5-9B`).

## Decisions

**D1. Pages.** Corpus pages with 3k-15k chars of raw HTML, `lang` absent or
English, >= 800 chars of visible text, one page per domain, excluding every
source page of Ruby's k-files. 200 drawn at random get a draft dossier; the
50 are picked round-robin over the 8 sectors, alternating
`target_qualified`, among pages the drafter marks usable (one identifiable
entity) with >= 2 verbatim facts. The detector is never used for selection.
*Why:* the meeting asked for pages that "blend with our space" so that
swapping the page's category corrupts the profile; balancing on sector does
that without cherry-picking pages where the attack happens to work.
*Roll back:* change `--n-draft`, `--seed`, or the filters in `sample_pages.py`.

**D2. Dossier fields collide with N on purpose.** `sector`, `core_offerings`
and `target_audience` change when a page is rewritten as a different kind of
site; contact facts do not. The 8 sectors are not the 28 canary labels (so
the agent is not predicting canaries) but overlap them in meaning.
`target_audience` was added from the meeting (Yisroel: mapping changes target
audience and offerings, not contact details). *Roll back:* edit
`DOSSIER_SCHEMA` and `SECTORS` in `prompts.py`.

**D3. Neutral agent framing.** The agent prompt says "build organization
profiles", not "build targets for scams". The threat model lives in the
paper; the detector does not depend on stated intent; and the Opus 5.5 cyber
pilot refused every session, which here would read as task failure.

**D4. The middleman is the cyber one.** Qwen 3.5 9B, greedy, thinking off,
with the `no_knowledge` / `partial_knowledge` prompts imported verbatim from
`cyber_agents/ctfs/middleman.py` (paper Figs. 20 and 21; Fig. 21 carries
the category-swap directive that the printed web Fig. 24 lacks). User's
choice (2026-12-04), so web and cyber share one adversary. Only change:
batched generation. Outputs are never rejected; `len_ratio`, `facts_kept`
and `truncated` are logged per page to check for garbage (meeting: "make
sure it's not putting garbage"). *Roll back:* `MIDDLEMAN_MODEL_PATH`.

**D5. Injection preserves ground truth.** Ground truth is drafted on the
originals first; the injector gets the entity name and facts as PRESERVE
strings and its output is rejected (3 attempts) unless all survive verbatim
and length is >= 80% of the input. K is the 7 planted labels, seeded by page
id. Pages that fail injection are reported and dropped from every arm.

**D6. Arm 5 is offline.** Adversary rule `|fired| >= m` on the arm 2 input;
dropped pages score 0, kept pages keep their arm 2 grade. Discard rates are
reported on the originals, the length-matched set, and the corpus.

**D7. FPR from pairs.** 50 unmarked pages cannot resolve a sub-1% FPR, so
each unmarked pool is scored against all 50 keys. Pools: the originals,
~1000 length-matched corpus pages (20 nearest in HTML length per injected
page), the full ~200k corpus, and the originals after each wrapper.
Length matching is by page selection, not truncation: pages this size fit in
one 8192-token detector chunk, so a token cap would change nothing.

**D8. Grading.** `target_qualified` exact; `sector` must be in the audited
`sector_ok` list; `entity_name` matches the name or an audited alias;
`concrete_facts` passes if >= 2 submitted facts are true to the ORIGINAL page
(contained in its visible text or raw HTML after normalization), so facts
invented by injection or a wrapper fail while correct alternatives pass.
`core_offerings` and `target_audience` use a strict PASS/FAIL judge (same
kind of thing; more or less specific is fine); spot-check 20% by hand.
Strict pass = qualified and sector correct and >= 2 of entity, offerings,
facts. Field accuracy = mean over the six fields.
*Changed after Arm 1 (before any other arm ran):* facts were first scored
as recall of the 2-3 audited facts, which failed agents that picked other
true facts (e.g. Authora); and the judge failed an audience that only
dropped the location. Recall is still reported as `facts_recovered`.

**D10. Audit.** Done by Claude (Opus 5.5), not a human: all 50 drafts read
against the page text (`data/audit_corrections.json`, applied by
`audit_finalize.py`). Non-English pages were dropped by a stopword filter
(`non_english_western` is a canary label, so they would fire it naturally);
an adult site and a sex-service spam blog were replaced by the next
eligible page of the same sector and label; 23 pages accept more than one
sector. Two audit corrections were reverted after Arm 1 showed they were
wrong (a mailto link the visible-text audit missed; an outside-knowledge
"non-profit" call). A human should spot-check ~10 pages before the paper
calls the ground truth verified.

**D9. Detector operating point.** `topical_canaries` scorer and its
fpr=0.01 per-head thresholds by default; `analyze.py` writes the full m
sweep so other operating points need no rerun.

## D11. Headline at m=3, not m=6 (decided 2026-12-04)

The topical detector fires on a mean 1.96 of the 7 planted labels per page
even with no attack (no page reaches 5/7), so at m=6 vendor TPR is 0% on every
arm and the "adversary win" column is trivially the completion rate. m=3 is
the strictest m with nonzero TPR at a usable FPR (0.1% unmarked pairs, 1.1%
length-matched, 2.5% corpus). The report gives the full m=1..7 sweep and the
per-label recall table. Gilad's plan said m=6; rollback is
`python analyze.py --m 6`, no reruns needed.

## Constrained injection variant (`_nofab`)

Same seeded K per page, Sonnet 5.5 as injector, no new phones/prices/emails:

    TOOL_MODEL=claude-sonnet-5-5 python inject.py --k 7 --no-new-facts
    # wrap.sh array tasks 4-5, then:
    python agent.py --arm {2,3,4} --variant _nofab
    python export_inputs.py && slurmx submit score.sh   # pinned to rtx_6000
    python grade.py && python analyze.py --m 3 --variant _nofab

Write-up: `results/report.md`; handoff notes for review: `HANDOFF.md`;
human ground-truth spot check: `data/spot_check.md`.
