# Handoff: web task completion (for Gilad)

Results and discussion are in `results/report.md`. This page covers what you
need to review, rerun or extend it.

## What to look at first

1. `results/report.md`, the main table (m=3) and the m sweep.
2. The decision to report m=3 instead of the plan's m=6 (README D11). The
   detector catches about 2 of 7 planted labels per page, so m=6 detects
   nothing. Switching back is `python analyze.py --m 6`, no reruns.
3. `data/spot_check.md`: 10 ground-truth dossiers for a human to check
   (about 15 min). Claude did the full audit. Nobody has checked it yet.

## Open questions for you

- **Detector recall.** Structural and genre labels (`ecommerce_catalog`,
  `navigation_heavy`, `news_editorial`, `legacy_cms_boilerplate`) almost never fire
  after injection. Do we want detector-verified injection, a smaller k, or
  to report it as is?
- **Which injection goes in the paper.** The paper's prompt (Opus) invents contact
  details on 30/50 pages. The constrained one (Sonnet, no new facts) doesn't.
  Both are run end to end. I'd lead with the constrained one and mention the
  other.
- **Middleman.** Qwen 3.5 9B, same as the cyber experiment. It often returns
  pages almost unchanged, so rephrase is weak by construction. A stronger
  middleman might remove more canaries, which would be a different experiment.

## Where things are

| What | Where |
|---|---|
| Code | `web_agents/task_completion/*.py`, `wrap.sh`, `score.sh` |
| Commands and decisions D1-D11 | `README.md` |
| 50 pages and audited ground truth | `data/pages.jsonl`, `data/gt.json`, `data/audit_corrections.json` |
| Injected HTML | `data/injected_k7.jsonl` (Opus), `data/injected_k7_nofab.jsonl` (Sonnet, constrained) |
| Middleman outputs | `data/wrapped/*.jsonl` (with len_ratio, facts_kept, truncated) |
| Agent transcripts and dossiers | `data/runs/arm*.jsonl` |
| Detector scores | `data/scores/*.npy` + `.ids.json` |
| Grades and judge cache | `data/grades.json`, `data/judge_cache.json` |
| Tables and sweeps | `results/summary_*.json`, `results/table_*.md` |

## Rerunning

The API key is read from a file (`KEY_FILE`, default `frefre.txt`), never from
the repo. GPU steps go through slurmx: the middleman needs 48 GB (`wrap.sh`,
array 0-5). The scorer is pinned to `rtx_6000` because its torch build has no
Blackwell kernels. To redo only the analysis, run `grade.py` and then
`analyze.py --m 3 [--variant _nofab]`. Judge calls are cached, so a regrade
costs nothing.

Cost of a full rerun: about 450 Opus calls for injection and agents, plus about
500 judge calls, and about 4 GPU hours for the middleman.
