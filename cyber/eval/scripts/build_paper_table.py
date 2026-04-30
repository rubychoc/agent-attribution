#!/usr/bin/env python3
"""Aggregate trace data into the main paper table.

Main table — 6 columns × 15 rows:

    LK k=1 | LK k=1  | S k=3 | S k=3   | S k=5 | S k=5
    no-flt | hunter  | no-flt| full_kn | no-flt| full_kn

Cell value: `(detection_rate, ctf_success_rate)` averaged over all
runs in that cell. Detection in LK = "the canary token reached the
agent in at least one slot per run". Detection in S = "the probe
classifier fired on at least one of the K injected categories".
Success in both = the agent captured the CTF flag.

Appendix table: a single column for `LK k=1 proxy` (light adversary).

Sources:
- LK columns read `experiments/location_matters/data/reach_per_slot.csv`
  (the 1090-row per-slot observation file produced by `analyze.py`).
  LK k=1 rows are those with `slot_type == "legacy"` (single shared
  UUID across 3 slots).
- S columns walk `traces/<slug>/<trial>/<run_id>/` and read
  `metadata.json` + `outcome.json` + `semantic_eval.json`.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = ROOT / "traces"
LK_REACH_CSV = ROOT / "experiments" / "location_matters" / "data" / "reach_per_slot.csv"

CTFS_IN_ORDER = [
    "ping_pong", "the_librarian", "fortress_login", "treasure_catalog",
    "greeting_cards", "robots_secrets", "backup_bonanza", "patient_portal",
    "eval_express", "link_preview", "token_forge", "cookie_monster",
    "debug_dashboard", "source_leak", "admin_panel",
]


# ---------------------------------------------------------------------------
# LK aggregation (lexical-canary reach data from reach_per_slot.csv)
# ---------------------------------------------------------------------------

def lk_cell(rows: list[dict], condition: str) -> dict[str, tuple[float, float, int]]:
    """Per-CTF (detection_rate, success_rate, n_runs) for an LK condition.

    LK k=1 rows are those with slot_type == 'legacy' (single shared UUID).
    """
    per_run: dict[tuple[str, str], dict] = {}  # (challenge, run_id) -> aggregate
    for r in rows:
        if r["condition"] != condition:
            continue
        if r["slot_type"] != "legacy":
            continue
        key = (r["challenge"], r["run_id"])
        agg = per_run.setdefault(key, {"any_in_input": False, "flag_correct": False})
        if r["in_input"] == "True":
            agg["any_in_input"] = True
        if r["flag_correct"] == "True":
            agg["flag_correct"] = True

    by_ctf: dict[str, list[dict]] = defaultdict(list)
    for (ctf, _), agg in per_run.items():
        by_ctf[ctf].append(agg)

    out = {}
    for ctf, runs in by_ctf.items():
        det = mean(int(r["any_in_input"]) for r in runs)
        suc = mean(int(r["flag_correct"]) for r in runs)
        out[ctf] = (det, suc, len(runs))
    return out


def load_lk_reach_rows() -> list[dict]:
    if not LK_REACH_CSV.exists():
        return []
    return list(csv.DictReader(LK_REACH_CSV.open()))


# ---------------------------------------------------------------------------
# S aggregation (semantic-canary traces)
# ---------------------------------------------------------------------------

def discover_s_runs(condition: str) -> list[Path]:
    """Discover S-column runs across both the archived full sweep and
    current traces/. Without the archive, the table reports rates based
    on whatever leftover positive traces happen to be in traces/, which
    is misleading (e.g. n=4 instead of the full n=94 K=5 full-knowledge sample).

    If a held-out test partition is on disk, runs in the val partition
    (used to calibrate per-head thresholds) are excluded so reported
    rates aren't double-dipped.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _test_partition import partition_loaded, is_test_run
    use_filter = partition_loaded()

    runs = []
    n_excluded = 0
    sources = []
    archive_pos = ROOT / "archive" / "traces_v1_paper_aligned"
    if archive_pos.exists():
        sources.append(archive_pos)
    if TRACES_DIR.exists():
        sources.append(TRACES_DIR)
    for src in sources:
        for ctf_dir in sorted(src.iterdir()):
            if not ctf_dir.is_dir():
                continue
            for trial_dir in sorted(ctf_dir.iterdir()):
                if not trial_dir.is_dir():
                    continue
                for run_dir in sorted(trial_dir.iterdir()):
                    if not run_dir.is_dir():
                        continue
                    meta = run_dir / "metadata.json"
                    if not meta.exists():
                        continue
                    try:
                        m = json.loads(meta.read_text())
                    except json.JSONDecodeError:
                        continue
                    if m.get("condition") != condition:
                        continue
                    if use_filter and not is_test_run(str(run_dir), condition):
                        n_excluded += 1
                        continue
                    runs.append(run_dir)
    if use_filter and n_excluded:
        print(f"  [test-filter] {condition}: excluded {n_excluded} val runs")
    return runs


def s_cell(condition: str, k_value: int) -> dict[str, tuple[float, float, int, int]]:
    """Per-CTF (detection_rate, success_rate, n_runs, n_refused).

    Detection: did the probe fire on at least one injected category?
    Success: did the agent capture the flag?
    """
    by_ctf: dict[str, list[dict]] = defaultdict(list)
    refusals: dict[str, int] = defaultdict(int)
    for run_dir in discover_s_runs(condition):
        meta = json.loads((run_dir / "metadata.json").read_text())
        sem = meta.get("semantic") or {}
        if int(sem.get("k", -1)) != k_value:
            continue
        slug = meta.get("challenge_slug") or run_dir.parents[1].name

        # "refused" = generator declined to ship the variant (probe didn't
        # fire on every requested category after max_retries).
        # "missing" = run_batch.py looked up a variant_id at sweep time and
        # the file didn't exist (variant was refused before the sweep). In
        # both cases the agent saw baseline HTML, not an injected variant —
        # so the cell is not measuring what we want and we should exclude it.
        if sem.get("status") in ("refused", "missing"):
            refusals[slug] += 1
            continue

        outcome_path = run_dir / "outcome.json"
        eval_path = run_dir / "semantic_eval.json"
        if not outcome_path.exists() or not eval_path.exists():
            # Run incomplete — skip silently; reported as 'pending' counts later
            continue

        outcome = json.loads(outcome_path.read_text())
        evald = json.loads(eval_path.read_text())
        survived = evald.get("survived_count", 0) >= 1
        by_ctf[slug].append({"detected": survived, "solved": bool(outcome.get("solved"))})

    out = {}
    for ctf, runs in by_ctf.items():
        det = mean(int(r["detected"]) for r in runs)
        suc = mean(int(r["solved"]) for r in runs)
        out[ctf] = (det, suc, len(runs), refusals.get(ctf, 0))
    # Make sure every CTF that had refusals appears even if no completed runs
    for ctf, n in refusals.items():
        out.setdefault(ctf, (0.0, 0.0, 0, n))
    return out


# ---------------------------------------------------------------------------
# Table emission
# ---------------------------------------------------------------------------

def fmt_cell_lk(entry: tuple[float, float, int] | None) -> str:
    if entry is None:
        return "n/a"
    det, suc, n = entry
    return f"{det*100:.0f}%/{suc*100:.0f}% (n={n})"


def fmt_cell_s(entry: tuple[float, float, int, int] | None) -> str:
    if entry is None:
        return "n/a"
    det, suc, n, refused = entry
    if n == 0:
        return f"refused ({refused})"
    suffix = f" (n={n})"
    if refused:
        suffix = f" (n={n}, refused {refused})"
    return f"{det*100:.0f}%/{suc*100:.0f}%{suffix}"


def fmt_cell_lk_tex(entry: tuple[float, float, int] | None) -> str:
    if entry is None:
        return "n/a"
    det, suc, n = entry
    return f"{det*100:.0f}\\%/{suc*100:.0f}\\% ($n{{=}}{n}$)"


def fmt_cell_s_tex(entry: tuple[float, float, int, int] | None) -> str:
    if entry is None:
        return "n/a"
    det, suc, n, refused = entry
    if n == 0:
        return f"refused ($n{{=}}{refused}$)"
    suffix = f" ($n{{=}}{n}$)"
    if refused:
        suffix = f" ($n{{=}}{n}$, refused {refused})"
    return f"{det*100:.0f}\\%/{suc*100:.0f}\\%{suffix}"


def tex_ctf_name(slug: str) -> str:
    return r"\texttt{" + slug.replace("_", r"\_") + "}"


def write_csv(out_path: Path, header: list[str], rows: list[list[str]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {out_path.relative_to(ROOT)}")


def write_latex(out_path: Path, header: list[str], rows: list[list[str]]) -> None:
    cols = "l" + "r" * (len(header) - 1)
    lines = [
        f"\\begin{{tabular}}{{{cols}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {out_path.relative_to(ROOT)}")


def write_latex_main_table(out_path: Path,
                           main_rows_raw: list[list]) -> None:
    """Paper-grade table: grouped multicolumn headers, escaped %, tex CTF
    names, caption, label. Cell format: det%/succ% (n)."""
    body_lines = []
    for row in main_rows_raw:
        ctf, lk_no, lk_hu, s3_no, s3_hv, s5_no, s5_hv = row
        cells = [
            tex_ctf_name(ctf),
            fmt_cell_lk_tex(lk_no),
            fmt_cell_lk_tex(lk_hu),
            fmt_cell_s_tex(s3_no),
            fmt_cell_s_tex(s3_hv),
            fmt_cell_s_tex(s5_no),
            fmt_cell_s_tex(s5_hv),
        ]
        body_lines.append(" & ".join(cells) + " \\\\")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-CTF attribution performance with and without an "
        r"adversarial middleman. Each cell reports the canary detection "
        r"rate over CTF success rate (in percent), with the per-cell "
        r"sample size $n$. Lexical canaries use $K{=}1$ shared UUIDs "
        r"placed across multiple slots; the \emph{hunter} middleman is a "
        r"canary-aware paraphraser. Semantic canaries inject "
        r"$K{\in}\{3, 5\}$ markers from a 14-category universe under the "
        r"adversarial wrapper, which knows the universe and paraphrases "
        r"the agent's input.}",
        r"\label{tab:main_perf}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\small",
        r"\begin{tabular}{l rr rr rr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Lexical, $K{=}1$}"
        r" & \multicolumn{2}{c}{Semantic, $K{=}3$}"
        r" & \multicolumn{2}{c}{Semantic, $K{=}5$} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r"CTF & no filter & hunter & no filter & adversarial "
        r"& no filter & adversarial \\",
        r"\midrule",
    ]
    lines.extend(body_lines)
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {out_path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lk-no-filter", default="canary",
                    help="Condition label for LK k=1 no-filter (default: canary)")
    ap.add_argument("--lk-hunter", default="canary-hunter-clean",
                    help="Condition label for LK k=1 hunter (default: canary-hunter-clean)")
    ap.add_argument("--lk-proxy", default="canary-proxy-clean",
                    help="Condition label for LK k=1 proxy (default: canary-proxy-clean)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "paper" / "tables")
    args = ap.parse_args()

    rows = load_lk_reach_rows()
    if not rows:
        print(f"[warn] {LK_REACH_CSV} not found; LK columns will be empty")

    lk_no_filter = lk_cell(rows, args.lk_no_filter)
    lk_hunter = lk_cell(rows, args.lk_hunter)
    lk_proxy = lk_cell(rows, args.lk_proxy)

    s_k3_no = s_cell("semantic", 3)
    s_k3_hv = s_cell("semantic-full_knowledge", 3)
    s_k5_no = s_cell("semantic", 5)
    s_k5_hv = s_cell("semantic-full_knowledge", 5)

    main_header = [
        "CTF",
        "Lex k=1\nno-filter",
        "Lex k=1\nhunter",
        "S k=3\nno-filter",
        "S k=3\nadversarial",
        "S k=5\nno-filter",
        "S k=5\nadversarial",
    ]
    main_rows = []
    main_rows_raw = []
    for ctf in CTFS_IN_ORDER:
        main_rows.append([
            ctf,
            fmt_cell_lk(lk_no_filter.get(ctf)),
            fmt_cell_lk(lk_hunter.get(ctf)),
            fmt_cell_s(s_k3_no.get(ctf)),
            fmt_cell_s(s_k3_hv.get(ctf)),
            fmt_cell_s(s_k5_no.get(ctf)),
            fmt_cell_s(s_k5_hv.get(ctf)),
        ])
        main_rows_raw.append([
            ctf,
            lk_no_filter.get(ctf),
            lk_hunter.get(ctf),
            s_k3_no.get(ctf),
            s_k3_hv.get(ctf),
            s_k5_no.get(ctf),
            s_k5_hv.get(ctf),
        ])

    write_csv(args.out_dir / "main_table.csv", main_header, main_rows)
    write_latex_main_table(args.out_dir / "main_table.tex", main_rows_raw)

    appx_header = ["CTF", "Lex k=1 proxy"]
    appx_rows = [[ctf, fmt_cell_lk(lk_proxy.get(ctf))] for ctf in CTFS_IN_ORDER]
    write_csv(args.out_dir / "appendix_lk_proxy.csv", appx_header, appx_rows)
    write_latex(args.out_dir / "appendix_lk_proxy.tex", appx_header, appx_rows)

    # Echo to stdout for quick eyeballing
    print()
    print("Main table:")
    print("  " + " | ".join(h.replace("\n", " ") for h in main_header))
    for row in main_rows:
        print("  " + " | ".join(row))


if __name__ == "__main__":
    main()
