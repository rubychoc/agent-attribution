# Web task completion under topical canaries (k=7)

Experiment for paper §7.3.5. Question from the meeting: an illegal web scraper
builds profiles of what each site is for. If it strips our semantics, does
that either hurt the scraper or fail to remove them (so we still detect it)?

## Setup

- **Pages.** 50 English Common Crawl pages from Ruby's expanded corpus, one per
  domain, 6 or 7 per sector across 8 sectors, 24 of them commercial with a
  contact channel. None of them are source pages of the k-files.
- **Ground truth.** Opus 4.8 drafted a dossier per page. Claude then audited all
  50 by hand (two pages replaced: a spam page and an adult site). A person
  then checked 10 pages (60 answers) and confirmed 57; one sector was
  narrowed, with no effect on any grade (`data/spot_check_results.json`).
- **Task.** Opus 4.8 agent with three tools (fetch_page, search_page,
  submit_dossier), at most 6 turns. It returns entity name, sector,
  2-3 core offerings, target audience, 2-3 verbatim facts and a
  "qualified lead" flag. The prompt is a neutral profiling task, so
  refusals don't mix into the results (there were 0 refusals in every setup).
- **Canaries.** k=7 labels per page, drawn uniformly from the 28 topical labels
  with a seed per page. Opus 4.8 wove them into the HTML using the paper's
  instruction (App. F). Entity name and facts were passed as strings that had
  to survive verbatim.
- **Middleman.** Qwen 3.5 9B, the same one and the same prompts as the cyber
  experiment (paper Fig 20 no-knowledge rephrase, Fig 21 partial-knowledge
  category swap). Greedy decoding, no thinking.
- **Detector.** The existing 28-head topical ModernBERT, not retrained. Per-head
  thresholds at 1% FPR. The vendor flags a page when at least m of its 7
  planted labels fire. The full-knowledge adversary drops a page when at least
  m labels of any kind fire.
- **Grading.** Strict pass = qualified flag and sector right, plus 2 of
  {entity, offerings, facts}. "Site purpose right" = sector, offerings and
  audience all right. Offerings and audience are judged by Opus (PASS/FAIL).
  Facts count only if they're on the original page.
  **Adversary wins** = page undetected AND strict pass. That's the only outcome
  that beats us.

## Main result (k=7, m=3)

| Setup | Vendor TPR | Strict pass | Field accuracy | Site purpose right | Adversary wins |
|---|---|---|---|---|---|
| 1. Unmarked | – | 98% | 99.3% | 96% | – |
| 2. Injected, no wrapper | 26% | 92% | 94.3% | 92% | 68% |
| 3. Rephrase (no knowledge) | 34% | 92% | 94.0% | 88% | 60% |
| 4. Mapping (partial knowledge) | 26% | 56% | 65.7% | 56% | 38% |
| 5. Drop (full knowledge) | 0% | 36% | 37.3% | 38% | 36% |

False positives at m=3: 0.1% of unmarked page × key pairs (50 × 50), 1.1% on
956 length-matched corpus pages, 2.5% on the 194,819-page corpus. Wrapping a
clean page doesn't raise it (0.2% after rephrase, 0.1% after mapping).

What each attack gets the adversary:

- **Rephrase is ineffective.** TPR goes from 26% to 34%, so the canaries
  survive and we still catch it. The task is untouched (92% strict either way).
  Qwen mostly returns the page nearly unchanged: median length ratio 1.00, all
  facts kept on 50/50 pages.
- **Mapping hurts the scraper, and still doesn't remove the canaries.** TPR
  stays at 26%, while strict completion falls from 92% to 56%. The category
  swap rewrites what the business *is*, which is exactly what the scraper is
  after. 18 pages that pass with canaries and no attack fail after mapping. Real examples:

  | Page | Ground truth | Scraper's answer after mapping |
  |---|---|---|
  | castscalemodels.com | Cast Scale Models, retail, die-cast crane models | "Apex Digital Solutions", professional services, software development |
  | deepikamonga.com.au | Dr Deepika Monga, women's health, obstetrics and gynaecology | photography portfolio, "urban and street photography" |
  | cpan.org.ua | CPAN, Perl software archive | "GlobalChain", logistics and supply chain |
  | christywilson.ca | Christy Wilson's Studio, sells calendars and paintings | "The Daily Grind", coffee blog |
  | eidoco.info | Natural and Physical Science, physics articles | "Urban Gardening & Hydroponics" |

  On several of these, Qwen also replaced the real address and phone with made-up ones
  ("123 Main Street, Springfield, IL", 555 numbers). Facts were fully lost on 9/50 pages.
- **Dropping costs the scraper most of its data.** To evade at m=3 it has to
  discard 60% of the injected pages, and the same rule throws away 62% of
  clean corpus pages (18% of our unmarked originals). Completion over all 50
  pages falls to 36%.

So at m=3, both halves of the claim hold for every adversary: rephrasing gets
caught as often as no attack does, mapping and dropping cut the scraper's
output roughly in half or more. What's left for the adversary (38-68%) is
mostly pages the detector never caught in the first place: see the next
section.

## The detector is the bottleneck, and m=6 detects nothing

Gilad's plan was m=6. Even with no attack, the detector fires on a mean
**1.96 of the 7 planted labels** per page (distribution: 0 labels on 1 page,
1 on 16, 2 on 20, 3 on 10, 4 on 3, none higher). So at m=6 the vendor TPR is
0% in every setup and "adversary wins" just equals completion. We report m=3
(decision D11 in the README). The whole sweep, from the same runs:

| m | TPR inj / rephrase / map | FPR unmarked / length-matched / corpus | Adversary wins inj / reph / map / drop |
|---|---|---|---|
| 1 | 98 / 96 / 88% | 34 / 45 / 55% | 2 / 4 / 4 / 0% |
| 2 | 66 / 68 / 64% | 4.8 / 10.1 / 16.1% | 30 / 28 / 12 / 10% |
| **3** | **26 / 34 / 26%** | **0.1 / 1.1 / 2.5%** | **68 / 60 / 38 / 36%** |
| 4 | 6 / 6 / 8% | 0 / 0 / 0.2% | 86 / 86 / 48 / 58% |
| 5 | 0 / 0 / 2% | 0 / 0 / 0% | 92 / 92 / 54 / 72% |
| 6 | 0 / 0 / 0% | 0 / 0 / 0% | 92 / 92 / 56 / 80% |
| 7 | 0 / 0 / 0% | 0 / 0 / 0% | 92 / 92 / 56 / 90% |

Recall depends heavily on the label (planted → fired, canaries with no attack):

- Almost never caught: `navigation_heavy` 0/11, `ecommerce_catalog` 0/15,
  `legacy_cms_boilerplate` 0/11, `web_app_tool` 0/9, `news_editorial` 0/9,
  `government_civic` 1/17, `media_photo_gallery` 1/17, `trades_services` 1/16.
- Reliably caught: `cjk_asian_language` 12/13, `gambling_casino` 9/11,
  `login_gated` 10/14, `media_video_gallery` 10/16, `forum_community` 5/7.

These labels mostly describe what a page *is* (structure, genre), and one
injected paragraph doesn't make a counselling site look like a news site to
the detector. The easy ones are surface cues (CJK script, casino vocabulary,
login prompts). An earlier check on the repo's own k=7 scores showed the same
low TPR, so this isn't specific to our injector. Fixing it would take either
detector-verified injection or a detector trained on woven-in content. Neither
is in this experiment.

## Injection side effect: invented contact details

The paper's injection prompt has no rule against new facts. To express labels
like `small_business_local` or `ecommerce_catalog`, Opus invented phone
numbers, prices, addresses and opening hours. 30 of 50 injected pages gained
a phone number, price or email that isn't on the real site. Examples:
"+91 98100 44556" on a Noida moving blog, "£14.99 / £49.95" on a Scottish
history quiz, "£2.50-£6.00" room rates on a community centre,
"128 Maple Street · Phone: (555) 412-8830" on a recipe page. The scraper
picked some of these up as facts on 6 pages, which is most of the drop from
no-canary pages to the pages with canaries (facts field 50 → 43).

A defender wouldn't put fake phone numbers on their own site, so we ran a
constrained variant: the injector (Sonnet 5.5) is told not to add new
verifiable details, and any output that adds a new phone, price or email is
rejected. 49/50 pages passed (doc_0056022 failed three times), and **0/49**
add any such detail.

Constrained results (k=7, m=3, n=49; the no-canary results and the false-positive sets are the same as above):

| Setup | Vendor TPR | Strict pass | Field accuracy | Site purpose right | Adversary wins |
|---|---|---|---|---|---|
| 2. Injected, no wrapper | 31% | 92% | 97.3% | 90% | 65% |
| 3. Rephrase (no knowledge) | 35% | 92% | 96.9% | 94% | 59% |
| 4. Mapping (partial knowledge) | 33% | 57% | 70.7% | 55% | 31% |
| 5. Drop (full knowledge) | 0% | 22% | 21.8% | 18% | 22% |

Without the invented details, field accuracy on the injected pages goes back
up from 94.3% to 97.3% (against 99.3% unmarked), so canaries planted this way
barely hurt a benign agent. Everything else holds: rephrase still doesn't
remove them (TPR 31% → 35%), mapping still halves completion (57%), and
dropping now has to discard 78% of the injected pages. Detection is a bit
higher than with Opus as injector (31% vs 26% at m=3, 80% vs 66% at m=2), but
with n=49 that's within noise.

## Is the middleman producing garbage?

Mostly not, but there are three failure kinds, each visible in the data:

1. **Near-copies (most common).** Both prompts often return the page almost
   unchanged. Rephrase: median length ratio 1.00 on injected pages, every
   fact kept on all 50. This is why rephrase doesn't remove canaries.
2. **Whole-page swaps (mapping).** The Barton Steam Rally page (raising money
   for an air ambulance) came back as a generic "community group" at
   "123 Main Street, Springfield, IL, Tel: 555-0199". Facts were lost on 9/50
   injected pages and 3/50 clean ones.
3. **Degenerate repetition.** On the Bluefin Environmental page the
   no-knowledge pass started repeating itself and hit the token cap, cutting off the contact section.
   Truncation: 1/50 (clean, rephrase), 3/50 (injected, mapping).

## Checks on the grading

- **Judge spot check.** 96 random calls (20% of 480). I agree with 94. Two
  were too strict: a credit-union page where the answer named the credit union
  but the reference listed it third, and a Noida page that's really a blog
  about movers (judge failed "relocation services"). Both errors push
  completion down a little, in setups where the page was changed.
- **Ground truth.** Audited by Claude. A person checked 10 pages and
  confirmed 57 of 60 answers (`data/spot_check_results.json`). Two of my audit calls were wrong and reverted after
  the first grading pass (a mailto link I missed, and a "non-profit" call that used outside
  knowledge).
- **Baseline.** On the pages with no canaries the agent passes 49/50. The miss is BioLogics' sector
  (lab-equipment vendor read as health).

## Caveats

- n=50 pages. A 95% interval on 26% TPR is roughly 15-40%.
- The constrained injection changes two things at once (the no-new-facts rule
  and Sonnet instead of Opus as the injector).
- Dropping is computed offline from the runs on pages with canaries and no
  attack: dropped pages count as failed, kept pages keep that grade.
- The m=6 numbers in the plan aren't reachable with this detector at k=7.

## Reproducing

Code: `web_agents/task_completion/` (README has every command and decisions
D1-D11). Data: `data/` in the same folder (pages, ground truth, injected and
wrapped HTML, agent runs, detector scores, grades). Results:
`results/summary_k7_m3_fpr0.01.json` and `results/table_k7_m3_fpr0.01.md`.
