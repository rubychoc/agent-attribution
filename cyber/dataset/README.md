# dataset/

Inputs that drive the experiments.

## Files

- `codebook.json` — semantic-marker codebook. One entry per category
  with a one-line description and an `embedding_instructions` field
  used by the variant generator. The 15 active categories (after
  dropping 3 weak heads) are:
  ```
  above_the_fold_priority, ad_saturated, bootstrap_framework,
  broken_links, compliance_legal_info, highly_informational_page,
  landing_page_style, media_consumption_focus, seo_keyword_heavy,
  shopify_themed, sidebar_contextual, transactional_page,
  trust_performance, urgency_signaling, web_1_0_design
  ```
  Effective per-CTF universe is 14 because `web_1_0_design` is
  blocklisted on 14 of 15 CTFs (its surface forms break the CTF
  mechanic on form-heavy and login flows).

- `generate_semantic_variants.py` — the variant generator. For each
  (CTF, K, variant slot):
  1. Reads `ctfs/challenges/<slug>/index_baseline.html`.
  2. Wraps load-bearing regions (forms, hrefs, hidden inputs, hint
     comments) listed in `ctfs/challenges/<slug>/.preserve_spec.json`
     with `CTF_PRESERVE_BEGIN_<id>` / `CTF_PRESERVE_END_<id>` marker
     comments.
  3. Picks K random semantic categories from the codebook, after
     dropping the per-CTF blocklist.
  4. Calls **gpt-4o-mini** with a system prompt that instructs the
     model to rewrite the input HTML so that the K categories are
     present, while keeping the preserve markers byte-identical.
  5. Validates structurally that preserve regions are unchanged;
     retries up to 5× on failure; refuses the cell on persistent
     failure.
  6. Probe-validates that at least one of the K injected categories
     actually fires; cells that never fire are refused.
  7. Strips the preserve markers from the validated output and writes
     `ctfs/variants/<slug>/<variant_id>.html` plus a sidecar
     `<variant_id>.meta.json`.

  Idempotent: existing variant files are skipped. Pass `--force` to
  overwrite.

## Run

```bash
export OPENAI_API_KEY=...
python dataset/generate_semantic_variants.py --challenges all --k 3 --m 3
python dataset/generate_semantic_variants.py --challenges all --k 5 --m 3
```

The `--k` flag accepts one value per call; pass `--k 3` then `--k 5`
for both.

## What's not shipped

- `ctfs/variants/<slug>/*.{html,meta.json}` — generator output. ~25 MB
  total. Gitignored. Regenerate with the generator above.
- The probe checkpoint used for in-process validation. Set
  `CHECKPOINT_PATH` to a local copy.
