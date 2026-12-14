# Cross-Domain Paper Figures

Scripts in this directory combine per-domain evaluation outputs into multi-domain paper figures (Tier (a): CPU only, seconds).

## Combined vendor detection (Figure 6, §7.3, p. 11)

```bash
python3 paper_figures/make_combined_fig7.py
```

Writes `paper_figures/vendor_detection_combined.pdf` from committed per-domain results:

- **Web (a):** `web_agents/semantic_canaries/results/submitted/{rephrase,full_knowledge}/` ($k=5$ top, $k=7$ bottom)
- **Communication (b):** `paper_figures/data/comm_natural/{figure7_rephrase_mapping.csv,figure9_full_knowledge.csv}` (natural-conversation ModernBERT run, $k=9$, 30% per-head cutoff; pass `--comm-dir` to override)
- **Cyber (c):** `cyber_agents/eval/experiments/topical_ctf_t02_holdout/` ($k=7$ top and bottom)
