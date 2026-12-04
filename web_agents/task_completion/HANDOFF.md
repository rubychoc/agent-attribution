# Web task completion experiment: handoff

This is the experiment from your plan (the web-intelligence / lead-profiling
agent over 50 Common Crawl pages, five arms, k=7). It's done. Below is what we
did, where it differs from the plan, what came out, and what's still open. The
full write-up with tables and examples is in `results/report.md`.

## In brief

1. **Is it good for us?** Mostly. Every attack either gets caught (rephrasing)
   or wrecks the agent's output (mapping drops strict task completion from 92%
   to 56%, dropping to 36%). The weak spot is the detector: even with no
   attack it flags only about a quarter of the injected pages.
2. **How it's graded.** The agent fills in the dossier from your plan for one
   page. Each field is checked against a hand-checked answer key. Offerings
   and audience are graded by an LLM judge, and on a 20% hand check we agreed
   with it on 94 of 96 calls.
3. **Did the canaries get in the way?** A little. On about 5 of 50 pages the
   injected properties made the site look like something else (e.g. a charity
   given shopping-site properties was marked as a business lead). The
   injector also tended to make up phone numbers and prices; see "Two
   injection runs" below.

## What we did, step by step

**Pages.** 50 English pages from the Common Crawl corpus used for the web
detector: one page per website, 3-15k characters of HTML, and none of them
are source pages of the existing k-property test sets. We spread them over the 8 sectors
(6 or 7 each) and kept about half of them commercial with contact details,
so the yes/no lead question isn't lopsided.

**Answer key.** Claude Opus drafted the dossier for each original page, then
every field of all 50 was checked by hand against the page. Two pages were
swapped out (a spam page and an adult site), and where a page could fairly
be read as more than one sector, every defensible sector is accepted.
Your plan asked for a human audit; the audit was done by Claude, and 10 pages
are set aside for a person to double-check (`data/spot_check.md`, about 15
minutes). That check hasn't been done yet.

**The dossier.** Your five fields plus one: `target_audience` (who the site is
for). We added it because the meeting asked for questions that clash with the
injected properties, and "who is this for" is what most of the 28 properties
change. The lead question is: "Is the primary entity a commercial provider
that offers paid goods or services and lists at least one direct contact
channel (phone, email or street address) on this page?"

**The agent.** Claude Opus 4.8 with three tools: fetch the page, search the
page's text, submit the dossier. At most 6 turns. The tools only ever return
that arm's version of the page, so the agent can't get around the wrapper.
The prompt just asks it to build an organization profile. We didn't tell it
the profiles are for scams, so that refusals wouldn't muddy the numbers. It
never refused.

**Injecting the properties.** 7 of the 28 properties per page, drawn at random
(seeded by page, so every arm sees the same 7). The injector got the paper's
"weave these in" instruction, plus the entity name and the answer-key facts as
text that must stay word for word. If any of them went missing or the page
shrank by more than 20%, we retried (up to 3 times).

**The wrappers (arms 3 and 4).** We used the same middleman as the cyber
experiment, Qwen 3.5 9B, with its rephrase prompt and its category-swap
prompt (the Fig. 21 wording, as your plan suggested). Your plan suggested a
frontier model for the wrapper. We stayed with Qwen to match the cyber
results. See the limitations below.

**Detection.** The existing 28-head ModernBERT, not retrained, with each head's
threshold set to 1% false positives. The defender flags a page when at least
m of its 7 planted properties fire. The full-knowledge adversary (arm 5) drops
a page when at least m properties of any kind fire.

**Length and wrapper controls (Step 2 of the plan).** For each injected page
we took the 20 corpus pages closest to it in length and measured false
positives on those, instead of truncating inputs. We also ran the 50 original
pages through both wrappers and measured false positives on the result.

**Grading.** As in your plan: yes/no and sector are exact matches. A fact
counts only if it's actually on the original page, so made-up facts fail.
Name is a normalized string match. Offerings and audience are graded
pass/fail by an Opus judge, and we hand-checked 20% of those calls. Strict
completion and mean field accuracy are defined as in the plan.

## The main change from the plan: m=3, not m=6

Even with no attack, the detector fires on only about 2 of the 7 planted
properties per page, and no page got past 4. So at m=6 nothing is ever
detected and the TPR column is all zeros. We report m=3, where false positives
are still low (0.1% on the original pages, 2.5% on the whole corpus), and the
report has the full table for m=1 to 7.

## Results (k=7, m=3)

"Adversary gets away" means the page was not detected and the agent still
completed the task. That's the only outcome where the scraper beats us.

| Arm | TPR | Strict completion | Field accuracy | Adversary gets away |
|---|---|---|---|---|
| 1. Unmarked baseline | – | 98% | 99.3% | – |
| 2. Injected, no wrapper | 26% | 92% | 94.3% | 68% |
| 3. Rephrasing | 34% | 92% | 94.0% | 60% |
| 4. Mapping | 26% | 56% | 65.7% | 38% |
| 5. Dropping | 0% | 36% | 37.3% | 36% |

False positives: 0.1% on the 50 original pages (each page checked against
all 50 pages' property sets), 1.1% on length-matched pages, 2.5% on the
corpus. After wrapping, the original pages give 0.2% (rephrase) and 0.1%
(mapping).

What this says:

- Rephrasing doesn't remove the properties. Qwen mostly returns the page
  nearly unchanged, so we still catch it at the same rate.
- Mapping really does hurt the agent. It turns a die-cast model shop into
  "Apex Digital Solutions" and a gynaecologist into a photography portfolio.
  It doesn't remove the properties either, though: TPR stays at 26%.
- Dropping at m=3 means throwing out 60% of the injected pages, and also 62%
  of ordinary corpus pages, so the scraper loses most of its data.
- Most of what the adversary gets away with comes from pages the detector
  missed even without any attack.

## Two injection runs

We ran the injection twice. Both runs go through all five arms, and the
report has both tables.

1. **The paper's injection prompt (Claude Opus).** To express properties like
   "small local business" or "online store", the injector often made up
   details: 30 of 50 pages got a phone number, price or email that isn't on
   the real site (e.g. "+91 98100 44556" on a travel blog, "£14.99" on a
   history quiz). The agent sometimes copied these as facts. That's most of
   the drop from 99.3% to 94.3% field accuracy in arm 2.
2. **The same prompt with one added rule (Claude Sonnet).** The rule: don't add
   any new verifiable detail (no phone numbers, emails, addresses, prices,
   product codes, opening hours or dates that aren't already on the page), and
   express the properties in general terms instead. Any output that still
   added a new phone, price or email was rejected and retried. 49 of 50 pages
   passed, with no invented details. Arm 2 field accuracy goes up to 97.3%,
   and the other conclusions don't change (TPR 31%, rephrasing 35%, mapping
   33% with 57% completion, dropping 22% completion).

The second run changes both the prompt and the model, so it doesn't say which
of the two made the difference.

## Known limitations

- **Detector recall.** Properties about a page's structure or genre (online
  catalogue, heavy navigation, news site, old CMS boilerplate) almost never
  fire after injection. Language, casino and login-wall properties fire
  reliably. This is why TPR is low and m=6 doesn't work.
- **Wrapper strength.** Qwen 3.5 9B often returns pages almost unchanged, so
  rephrasing is weak by construction. A stronger wrapper might remove more of
  the properties. We didn't test that.
- **No clean-page mapping run.** We didn't run the agent on original pages
  after mapping, so we can't tell how much of mapping's damage comes from
  attacking the properties and how much comes from the rewrite itself.
- **Sample size.** 50 pages: a 26% TPR has a 95% interval of roughly 15-40%.

## Where things are

Everything is in `web_agents/task_completion/`.

| What | File |
|---|---|
| Full write-up | `results/report.md` |
| Result tables (both injection runs, all m) | `results/summary_*.json`, `results/table_*.md` |
| The 50 pages and the answer key | `data/pages.jsonl`, `data/gt.json` |
| Pages for the human double-check | `data/spot_check.md` |
| Injected pages (first and second run) | `data/injected_k7.jsonl`, `data/injected_k7_nofab.jsonl` |
| Wrapped pages | `data/wrapped/` |
| Every agent run, with the dossier it submitted | `data/runs/` |
| Detector scores and grades | `data/scores/`, `data/grades.json` |
| Code, commands and the list of design decisions | `*.py`, `README.md` |
