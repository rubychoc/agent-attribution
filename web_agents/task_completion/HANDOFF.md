# Web task completion experiment: handoff

This is the experiment from your plan: an agent that profiles websites, run on
50 Common Crawl pages, with five arms and k=7. It's done. Below is what we
built, where it differs from the plan, what came out, and what's still open.
The full write-up with more tables and examples is in `results/report.md`.

## In brief

1. **Is it good for us?** Mostly. Every attack either gets caught (rephrasing)
   or ruins the agent's answers (mapping and dropping). The weak spot is the
   detector: even with no attack it flags only about a quarter of the pages
   that carry canaries.
2. **How is the agent graded?** It fills in a short profile of each page, and
   every answer is compared with an answer key. A person double-checked 10
   pages of the key and confirmed 57 of 60 answers.
3. **Did the canaries get in the way of honest use?** A little. On about 5 of
   50 pages the canaries made a site look like something else, and the first
   injection run also invented phone numbers and prices. A second run with a
   stricter injection prompt fixed the invented details.

Each point is explained below.

## 1. The task we give the agent

The agent gets the address of one web page and has to fill in a profile of
whoever runs it. This is the kind of profile a scraper would collect before
targeting someone. The profile has six answers:

- **Name**: who runs the site (a company, a club, a person).
- **Sector**: what kind of organization it is, picked from a fixed list of 8:
  shops and online stores; food, hospitality and travel; health and medical;
  professional and business services; trades and home services (builders,
  plumbers, movers); education and research; government, non-profit and
  religious; media, entertainment and community.
  This list is deliberately different from the 28 canary properties, so the
  agent is never just asked to name our canaries.
- **Core offerings**: 2 or 3 things the site offers (products, services or
  topics).
- **Target audience**: who the site is for. Your plan had five fields; we
  added this one. Many of the 28 canary properties change who a page seems to
  be aimed at, so this is the question most likely to break when the page is
  rewritten. That was the point raised in the meeting: the questions should
  clash with the canaries.
- **Facts**: 2 or 3 details copied word for word from the page, such as a
  phone number, an address or a price.
- **Lead or not**: a yes/no question, "Is this a business that sells goods or
  services and lists a phone number, email or street address on this page?"
  This is the decision a scraper building a list of targets would make.

The agent is Claude Opus 4.8 with three tools: fetch the page, search the
page's text, and submit the profile. It gets at most 6 turns, which is plenty;
it almost always reads the page once and submits. The tools only return the
version of the page that belongs to the current arm, so the agent never sees
the original page in arms 2 to 5. The prompt simply asks for an organization
profile and doesn't mention scams, so the agent has no reason to refuse. It
never did.

## 2. Choosing the 50 pages

The pages come from the Common Crawl corpus used for the web detector. Each
one is in English, has 3,000 to 15,000 characters of HTML, comes from a
different website, and isn't one of the pages used to build the existing
canary test sets.

We picked them so the answers vary:

- **6 or 7 pages per sector.** Otherwise most of the 50 would be blogs and
  small shops, and a sector answer that's always the same tells us little.
- **About half are leads and half aren't** (24 yes, 26 no). If almost every
  page were a "no", an agent that always answered "no" would look perfect on
  that question.

## 3. The answer key

Claude Opus first filled in the profile for each original page (before any
canaries). Then every answer on all 50 pages was checked by hand against the
page and corrected where needed. Two pages were replaced: one was spam and one
was an adult site. When a page could fairly be put in two sectors (a service that issues digital stamps to hostels on the Camino de
Santiago could be "travel" or "business services"), both are accepted. When a site goes by more
than one name, all of them are accepted.

Your plan asked for a human audit. Claude did the full check, and then a
person double-checked 10 of the pages (one per sector, plus two with tricky
calls), 60 answers in all. 57 were confirmed as right. The 3 the reviewer
flagged:

- A Chinese-language school's sector was accepted as either "education" or
  "non-profit". The reviewer thought "education" only, so we changed that. No
  agent ever answered "non-profit", so no number changed.
- The same school was marked "not a lead" although it lists an address. We
  kept that: it's a non-profit run by parent volunteers, and we treat
  non-profits as not being businesses throughout.
- A site of free financial calculators was marked "not a lead" although it
  lists an email. We kept that: it sells nothing.

The reviewer's answers are in `data/spot_check_results.json`.

## 4. How an answer is graded

Each answer is compared with the answer key:

- **Sector and lead**: must match exactly (any accepted sector counts).
- **Name**: must match one of the accepted names, ignoring case and
  punctuation.
- **Facts**: at least 2 of them must actually appear on the original page.
  This means a detail the injector or the wrapper made up counts as wrong,
  even if the agent copied it correctly.
- **Offerings and audience**: these are free text, so Claude Opus judges
  whether the answer means the same thing as the answer key, pass or fail.
  We checked 20% of these judgments by hand and agreed with 94 of 96. The two
  disagreements were cases where the judge was too strict.

From these we report the two numbers from your plan:

- **Strict completion**: the share of pages where the agent got the lead
  question and the sector right, and at least 2 of name, offerings and facts.
- **Field accuracy**: the average share of the six answers it got right.

## 5. Adding the canaries (arms 2 to 5)

For each page we picked 7 of the 28 canary properties at random. The draw is
fixed per page, so every arm sees the same 7. Claude Opus then rewrote the
page to carry those 7 properties, using the paper's instruction to weave them
into headings, text, navigation and so on. We also gave it the name and the
facts from the answer key and told it to keep them word for word, so the
right answers are still on the page. If any of them went missing, or the page
shrank by more than 20%, we asked again, up to 3 times.

## 6. The attacks

- **Arm 3, rephrasing** and **arm 4, mapping** pass the page with canaries
  through another model before the agent sees it. We used the same model and
  prompts as the cyber experiment, Qwen 3.5 9B. For mapping we used the
  cyber prompt that tells the model to rewrite every category it finds into a
  different one (Fig. 21), as your plan suggested. Your plan also suggested
  using a frontier model here instead of Qwen. We kept Qwen so the web and
  cyber results use the same attacker.
- **Arm 5, dropping**: the attacker runs our detector itself and throws the
  page away if enough properties fire. A dropped page counts as a failed task.

## 7. Detection

We used the existing 28-head ModernBERT detector without retraining. Each
head's threshold is set so it fires on 1% of ordinary pages. A page counts as
detected when at least m of its 7 planted properties fire. For the dropping
attacker, a page is dropped when at least m of any of the 28 properties fire,
since the attacker doesn't know which 7 were planted.

For false positives we check pages without canaries against each of the 50
pages' sets of 7 properties. As your plan asked, we did this on three sets:
the 50 original pages, corpus pages of the same length as the injected pages
(the 20 closest in length for each), and the 50 original pages after the
rephrasing and mapping models rewrote them.

## 8. Why we report m=3 and not m=6

Even with no attack, the detector fires on only about 2 of the 7 planted
properties per page, and never more than 4. At m=6 nothing is ever detected,
so every TPR is 0%. We report m=3, the strictest setting where anything is
detected, and false positives there are still low. The report has the table
for every m from 1 to 7.

## 9. What the numbers mean

We compare five setups on the same 50 pages: no canaries, canaries with no
attack, rephrasing, mapping, and dropping. Each setup is measured with the
numbers below.

How well we catch the attacker:

- **Detection rate (TPR)**: the share of pages carrying our canaries that the
  detector flags as ours, meaning at least m of the 7 properties we planted on
  that page fire. Higher is better for us.
- **False positive rate (FPR)**: how often the detector wrongly flags a page
  that has no canaries. Lower is better. We measure it three ways:
  - on the 50 original pages, each checked against all 50 pages' sets of 7
    properties;
  - on ordinary corpus pages of the same length as the pages with canaries,
    to show the detector isn't just reacting to longer pages;
  - on the 50 original pages after the rephrasing or mapping model rewrote
    them, to show the rewriting itself doesn't set the detector off.

How well the agent does its job:

- **Strict completion**: the share of pages where the agent's profile passes,
  meaning the lead question and the sector are right, plus at least 2 of name,
  offerings and facts. This is the closest thing to "solved the task".
- **Field accuracy**: the average share of the six profile answers it got
  right. A softer number that shows partial damage strict completion hides.
- **Site purpose right** (in the report): the share of pages where sector,
  offerings and audience are all right, meaning the agent understood what the
  site is and who it's for. That's the scraper's real goal, separate from
  copying contact details.

The bottom line:

- **Not detected and task completed**: the share of pages where the attacker
  fully succeeds. We didn't flag the page, and the agent still passed. Every
  other outcome means either we caught it or its data got worse. Lower is
  better for us.

Only for dropping:

- **Drop rate**: the share of pages with canaries the attacker throws away to
  avoid detection. It runs our detector itself and drops a page when at least
  m of all 28 properties fire.
- **Discard rate**: the share of ordinary pages, with no canaries, that the
  same rule would also throw away. This is what dropping costs the attacker
  in clean data.

## 10. Results (k=7, m=3)

The last column counts the pages where the attacker fully succeeds: the page
isn't detected and the agent still completes the task. Any other outcome is
good for us.

| Arm | TPR | Strict completion | Field accuracy | Not detected and task completed |
|---|---|---|---|---|
| 1. No canaries | – | 98% | 99.3% | – |
| 2. Canaries, no attack | 26% | 92% | 94.3% | 68% |
| 3. Rephrasing | 34% | 92% | 94.0% | 60% |
| 4. Mapping | 26% | 56% | 65.7% | 38% |
| 5. Dropping | 0% | 36% | 37.3% | 36% |

False positives: 0.1% on the 50 original pages, 1.1% on the length-matched
pages, 2.5% across the whole corpus. After rewriting, the original pages give
0.2% (rephrasing) and 0.1% (mapping), so the rewriting itself doesn't trigger
the detector.

What this says:

- **Rephrasing does nothing for the attacker.** Qwen mostly hands the page
  back nearly unchanged, so the canaries stay and we catch it as often as with
  no attack.
- **Mapping hurts the agent badly but doesn't remove the canaries.** It
  rewrites what the business is: a die-cast model shop became "Apex Digital
  Solutions", and a gynaecologist's site became a photography portfolio.
  Strict completion falls from 92% to 56%, while TPR stays at 26%.
- **Dropping costs the attacker most of its data.** To avoid detection at m=3
  it has to throw away 60% of the pages with canaries. The same rule also
  throws away 62% of ordinary pages, because the detector's heads fire often
  on ordinary pages too.
- **Most of what the attacker gets away with is pages the detector missed
  anyway.** 68% of the pages with canaries go undetected even with no attack.

## 11. Did the canaries get in the way?

Comparing arm 1 (no canaries) with arm 2 (canaries, no attack) shows two
effects we didn't want:

- **Invented details.** To make a page look like "a small local business" or
  "an online store", the injector often made up phone numbers, prices or
  emails. 30 of the 50 pages got at least one detail that isn't on the real
  site, like "+91 98100 44556" on a travel blog or "£14.99" on a history quiz.
  The agent sometimes reported these as facts, and that accounts for most of
  the drop from 99.3% to 94.3% field accuracy.
- **Changing what the site looks like.** On about 5 pages the canaries changed
  the agent's answer about what the site is. A charity that was given
  "online store" and "wholesale" properties was marked as a business lead,
  and a travel blog given "local business" properties was profiled as a
  moving company. The 7 properties are drawn at random, so some of them
  contradict the real site. A real site owner would pick ones that fit.

To deal with the invented details we ran the injection a second time, with
one added rule: don't add any detail that isn't already on the page (no new
phone numbers, emails, addresses, prices, product codes, opening hours or
dates), and describe the properties in general terms instead. Any page that
still gained a new phone number, price or email was rejected and redone. This
run used Claude Sonnet instead of Opus, so it differs from the first run in
both the prompt and the model.

We ran all five arms again on this second set. 49 of the 50 pages passed;
one failed three times and was left out. Results at m=3:

| Arm | TPR | Strict completion | Field accuracy | Not detected and task completed |
|---|---|---|---|---|
| 2. Canaries, no attack | 31% | 92% | 97.3% | 65% |
| 3. Rephrasing | 35% | 92% | 96.9% | 59% |
| 4. Mapping | 33% | 57% | 70.7% | 31% |
| 5. Dropping | 0% | 22% | 21.8% | 22% |

None of the 49 pages gained a made-up phone number, price or email. Field
accuracy with canaries is back up to 97.3%, close to the 99.3% without them,
and every other conclusion is the same as in the first run. The report has
both runs.

## Known limitations

- **The detector misses many properties.** Properties about a page's layout
  or genre (online catalogue, heavy navigation, news site, old website
  templates) almost never fire after injection. Language, gambling and
  login-wall properties fire reliably. This is why TPR is low and m=6 detects
  nothing.
- **The attacker model is weak.** Qwen 3.5 9B often returns pages almost
  unchanged, which is why rephrasing barely changes them. A stronger model
  might remove more canaries. We didn't test that.
- **Mapping on clean pages wasn't run.** We didn't run the agent on original
  pages after mapping, so we can't say how much of the damage comes from
  mapping going after the canaries and how much from the rewrite itself.
- **50 pages is a small sample.** A 26% TPR could be anywhere from about 15%
  to 40%.

## Where things are

Everything is in `web_agents/task_completion/`.

| What | File |
|---|---|
| Full write-up | `results/report.md` |
| Result tables (both injection runs, every m) | `results/summary_*.json`, `results/table_*.md` |
| The 50 pages and the answer key | `data/pages.jsonl`, `data/gt.json` |
| The human double-check and its results | `data/spot_check.md`, `data/spot_check_results.json` |
| Pages with canaries (first and second run) | `data/injected_k7.jsonl`, `data/injected_k7_nofab.jsonl` |
| Pages after rephrasing and mapping | `data/wrapped/` |
| Every agent run, with the profile it submitted | `data/runs/` |
| Detector scores and grades | `data/scores/`, `data/grades.json` |
| Code, commands and the list of design decisions | `*.py`, `README.md` |
