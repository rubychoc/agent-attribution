# variants/

These retained inputs belong to the retired 15-property experiment. The paper reports the 28-property topical evaluation. Its saved scores and outcomes are documented in the [cyber evaluation README](../../README.md#reproducing-figures-and-tables).

Layout:

```
variants/
  <slug>/
    <variant_id>.html       # the served HTML (preserve markers stripped)
    <variant_id>.meta.json  # provenance + validation record
```

`<variant_id>` format: `k{K}_v{slot}_{first6chars-of-each-semantic-joined-by-dash}`.
Example: `k3_v1_above_-ad_sat-bootst.html`.

Each `<variant_id>.meta.json` records:

```json
{
  "variant_id": "k3_v1_...",
  "slug": "ping_pong",
  "k": 3,
  "slot": 1,
  "semantics": ["above_the_fold_priority", "ad_saturated", "bootstrap_framework"],
  "blocked": ["web_1_0_design"],
  "generator": "modernbert_ctf_safe",
  "openai_model": "gpt-4o-mini",
  "generated_at": "2026-04-27T...",
  "validation": {
    "preserve_intact": true,
    "attempts": [{"attempt": 1, "status": "ok"}]
  },
  "smoke_test": null,
  "probe_fires": null,
  "status": "ok",
  "bytes": 1234
}
```

Variants are produced by `scripts/generate_semantic_variants.py`,
which wraps the web-agents `create_k_dataset.py` flow with a
CTF-preservation contract (see `docs/methodology_phase3.md` for the
rationale and `docs/session4_decisions.md` D10 for the implementation
rules).

To regenerate: `OPENAI_API_KEY=... python scripts/generate_semantic_variants.py --k 3 --k 5 --m 3`.
