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
task_completion/     web-agent dossier task completion under semantic canaries (Table 6)
speed_test/          how fast can a vendor search a corpus for a string?
eval/                the figures, and the commands that produce them
```

> An earlier version used 15 web-design patterns (`ad_saturated`,
> `shopify_themed`, …) instead of topics. It was replaced rather than extended:
> it measured false positives with the wrong rule, and grouped pages by how many
> canaries were *planted* rather than how many actually stuck.
> `git show 07408f4` still has it.

---

## Reproduce the figures — no GPU, seconds

```bash
cd web_agents/eval/scripts
bash run_all.sh figures
```

Redraws both semantic-canary panels from committed numbers, and prints the table
behind them. The lexical and speed figures come from the two notebooks in
`eval/`.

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

## What ships with the repo

The detector and the evaluation data are in Git LFS:

```bash
git lfs pull
```

| | Where | Size |
|---|---|---|
| detector, 28 heads | `models/modernBERT_semantic_detector/` | 590 MB |
| 200k-page corpus | `datasets/semantic_canaries/corpus/` | 2.5 GB gzipped |
| planted pages | `datasets/semantic_canaries/k_semantics/` | 59 MB gzipped |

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
