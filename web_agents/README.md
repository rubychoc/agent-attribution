# web_agents

Can you tell which operator is running a web agent, by hiding a signal in the
pages it reads and looking for that signal later?

Two kinds of hidden signal are tested here:

- **Lexical** — a unique string (a UUID, a fake citation, hidden HTML), found by
  exact match. The question is whether it survives the agent's HTML cleanup.
- **Semantic** — the *topic* of the page, from a 28-label taxonomy
  (`news_editorial`, `gambling_casino`, …), found by a ModernBERT classifier.
  There is no string to strip, so the attack that matters is paraphrasing.

```
lexical_canaries/    does the string survive extraction?
semantic_canaries/   does the classifier find the planted topics?
task_completion/     web-agent dossier task completion under semantic canaries (Tables 3 and 11)
speed_test/          how fast can a vendor search a corpus for a string?
eval/                the figures, and the commands that produce them
```

> An earlier version used 15 web-design patterns (`ad_saturated`,
> `shopify_themed`, …) instead of topics. It was replaced rather than extended:
> it measured false positives with the wrong rule, and grouped pages by how many
> canaries were *planted* rather than how many actually stuck.
> `git show 07408f4` still has it.

---

## Paper results

| Paper result | Code and saved results | How to view or regenerate |
|---|---|---|
| Figure 5 (§7.2, p. 11) · Lexical survival | [`eval/preprocessing_experiment_results.ipynb`](eval/preprocessing_experiment_results.ipynb) | Open the [saved top-eight plot](eval/figures/top_canary_types_mean_all_profiles.pdf) or run all notebook cells. |
| Figure 6(a) (§7.3, p. 11) and Tables 1–2 (§7.3, p. 12) · Semantic detection and dropping | [`eval/scripts/make_paper_figures.py`](eval/scripts/make_paper_figures.py), [`semantic_canaries/results/submitted/`](semantic_canaries/results/submitted/README.md) | Run `bash run_all.sh figures` from `web_agents/eval/scripts/` for the web plots and values. |
| Table 3 (§7.4, p. 13) and Table 11 (Appendix F, p. 28) · 500-page task completion | [`task_completion/v2/s500_analyze.py`](task_completion/v2/s500_analyze.py), [saved results and reproduction instructions](task_completion/README.md) | The task-completion guide shows the paper's operating points. Generate the corpus scores on GPU for a fresh full-corpus analysis. |
| Figure 9 (Appendix C, p. 22) · Exact search latency cited in §6.2 | [`eval/plot_speedtest.ipynb`](eval/plot_speedtest.ipynb), [`speed_test/results/`](speed_test/results/) | Run all notebook cells on the five saved timing logs. |

## Reproduce the figures from saved results

```bash
cd web_agents/eval/scripts
bash run_all.sh figures
```

Redraws both semantic-canary panels from committed numbers and prints the table
behind them.

For the lexical and search-speed figures, install Jupyter Notebook, NumPy,
pandas, Matplotlib, seaborn, and SciPy. From the repository root, start Jupyter
in `web_agents/eval/`.

```bash
cd web_agents/eval
jupyter notebook
```

Open each notebook and run all cells in order. Both notebooks use committed
results and can run offline.

| Paper figure | Notebook | PDF output |
|---|---|---|
| Figure 5 | [`preprocessing_experiment_results.ipynb`](eval/preprocessing_experiment_results.ipynb) | `eval/figures/lexical_survival.pdf`, plus `eval/figures/top_canary_types_mean_all_profiles.pdf` |
| Figure 9 | [`plot_speedtest.ipynb`](eval/plot_speedtest.ipynb) | `eval/figures/search_speed_plot.pdf` |

## Re-run the detector — GPU

```bash
bash run_all.sh scoring score-neg   # score the 200k-page corpus
bash run_all.sh scoring score-pos   # score the planted pages
bash run_all.sh scoring analyze     # rates + figures (no GPU)
```

Scores are stored raw, so trying a different threshold re-runs only `analyze`.

## Rebuild everything — GPU + OpenAI key

```bash
bash run_all.sh pipeline corpus        # download and clean the corpus
bash run_all.sh pipeline generate      # plant canaries
bash run_all.sh pipeline label         # label the training pages
bash run_all.sh pipeline verify-train  # re-check those labels
bash run_all.sh pipeline verify-test   # re-check the planted ones
bash run_all.sh pipeline build         # assemble + chunk the training set
bash run_all.sh pipeline train         # fine-tune the detector
bash run_all.sh pipeline sweep         # calibrate thresholds
```

The two `verify` stages are the slow ones, and the ones that matter: they decide
the answer key everything else is scored against. See
[`semantic_canaries/pipeline/`](semantic_canaries/pipeline/).

---

## Where to get the data and model

| Input | Where to place it | Source |
|---|---|---|
| Detector, 28 heads | `models/modernBERT_semantic_detector/` | Git LFS |
| 200k-page Common Crawl corpus | `web_agents/datasets/semantic_canaries/corpus/` | [Zenodo corpus and upstream download instructions](../README.md#common-crawl-data) |
| Planted pages | `web_agents/datasets/semantic_canaries/k_semantics/` | Git LFS |

Files are read compressed — nothing needs unpacking. The *training* corpus is
not included; the `pipeline` commands rebuild it.

## Setup

```bash
pip install torch transformers scikit-learn numpy pandas tqdm matplotlib seaborn beautifulsoup4
```

`OPENAI_API_KEY` is needed to plant canaries, label pages, or run the
paraphrasing attack. Nothing else requires it.

---

## One thing to know about the numbers

`7_semantics.json` is **not** a set of pages carrying 7 canaries. It holds pages
where 7 were *planted* — a verification pass then discards the ones that did not
really land. Every record keeps both:

- `semantics_original` — what was requested (always 7)
- `semantics` — what survived. **This is the real answer key.**

The two differ for most pages, so results are grouped by the second. Grouping by
the filename would measure the generator, not the detector.

## Going deeper

| | |
|---|---|
| [`semantic_canaries/`](semantic_canaries/) | the detector, the three adversaries, defender vs attacker |
| [`semantic_canaries/pipeline/`](semantic_canaries/pipeline/) | how the model and the data were built |
| [`datasets/semantic_canaries/`](datasets/semantic_canaries/) | what is inside the data files |
