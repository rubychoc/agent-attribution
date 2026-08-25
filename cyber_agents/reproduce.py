#!/usr/bin/env python3
"""Reproduce the paper figures and tables from the shipped data bundle.

This is the Tier (a) entry point. It runs two pipelines: the topical
(28-property) one, which is what every semantic-canary number and figure
currently in the paper comes from, plus the lexical-canary location
ablation; and the superseded (15-property) one, kept because it still
reproduces cleanly and its precomputed traces still ship, but whose own
output (headline table, per-category CSVs, m-of-K curves) is not
referenced anywhere in the current paper.

Required: dataset/traces/, dataset/variants/, eval/topical_runs_t02.json,
eval/topical_negatives_t02.json, and the per-experiment data directories.
None of the scripts here load the probe checkpoint or contact any
external service.

Run from cyber/:
    python reproduce.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "eval" / "scripts"
TOPICAL_SCRIPTS = SCRIPTS / "topical"
SUPERSEDED_SCRIPTS = SCRIPTS / "superseded"
SHARED_SCRIPTS = SCRIPTS / "shared"


TOPICAL = ROOT / "eval" / "experiments" / "topical_ctf_t02_holdout"

STEPS = [
    ("location-matters figure (lexical, in the paper)",
     [sys.executable, str(SHARED_SCRIPTS / "plot_location_matters.py")]),
    ("per-CTF breakdown table (not currently in the paper)",
     [sys.executable, str(SUPERSEDED_SCRIPTS / "build_paper_table.py")]),
    ("topical knowledge-escalation, asymmetry, utility figures (in the paper)",
     [sys.executable, str(TOPICAL_SCRIPTS / "topical_tpr_fpr.py"),
      "--runs", "eval/topical_runs_t02.json",
      "--negatives", "eval/topical_negatives_t02.json",
      "--holdout", "eval/ctf_holdout.json",
      "--out-dir", str(TOPICAL)]),
    ("topical per-property AUC + ROC figure (in the paper)",
     [sys.executable, str(TOPICAL_SCRIPTS / "analyze_t02_properties.py"),
      "--runs", "eval/topical_runs_t02.json",
      "--negatives", "eval/topical_negatives_t02.json",
      "--holdout", "eval/ctf_holdout.json",
      "--thresholds", "eval/ctf_thresholds_t02.json",
      "--adversary", "semantic-partial_knowledge",
      "--out", str(TOPICAL / "per_property_partial.json"),
      "--plot", str(TOPICAL / "figures" / "eyal_ctf_roc")]),
    ("topical paper panels (fig_ctf_knowledge, fig_ctf_utility, eyal_full_knowledge, eyal_rephrase)",
     [sys.executable, str(TOPICAL_SCRIPTS / "plot_topical_ctf.py"),
      "--results", str(TOPICAL), "--out", str(TOPICAL / "figures"),
      "--paper-k", "7", "5"]),
    ("check paper claims against data (topical, in the paper)",
     [sys.executable, str(TOPICAL_SCRIPTS / "check_paper_claims_t02.py")]),
    ("per-category survival CSVs + figures (superseded universe, not in the paper)",
     [sys.executable, str(SUPERSEDED_SCRIPTS / "analyze_per_category.py")]),
    ("m-of-K detection curves (superseded universe, not in the paper)",
     [sys.executable, str(SUPERSEDED_SCRIPTS / "build_fig_m_curves_k5.py")]),
    ("headline table (superseded universe, not in the paper)",
     [sys.executable, str(SUPERSEDED_SCRIPTS / "build_headline_figure.py")]),
    ("check paper claims against data (superseded universe, not in the paper)",
     [sys.executable, str(SUPERSEDED_SCRIPTS / "check_paper_claims.py")]),
]


def check_data_present() -> None:
    traces = ROOT / "dataset" / "traces"
    if not traces.exists():
        raise SystemExit(
            f"missing dataset/traces/. The reproducibility bundle ships the "
            f"593 final-paper trace runs at {traces.relative_to(ROOT)}. "
            f"Re-clone or download the bundle."
        )
    n_runs = sum(1 for _ in traces.glob("*/trial_*/*/metadata.json"))
    if n_runs < 500:
        raise SystemExit(
            f"dataset/traces/ has only {n_runs} runs; expected ~593. The "
            f"final-paper sweep is incomplete."
        )
    print(f"[plan] dataset/traces/: {n_runs} runs found")

    for name in ("topical_runs_t02.json", "topical_negatives_t02.json",
                 "ctf_holdout.json", "ctf_thresholds_t02.json"):
        p = ROOT / "eval" / name
        if not p.exists():
            raise SystemExit(
                f"missing eval/{name}. This caches the topical (28-property) "
                f"pipeline's per-label scores, which is what the paper's "
                f"cyber semantic-canary numbers now come from."
            )
    print("[plan] topical score/threshold caches: found")


def main() -> int:
    check_data_present()
    failures = []
    for name, cmd in STEPS:
        print(f"\n=== {name} ===")
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            failures.append(name)
            print(f"  [FAIL] {name}")
    print()
    if failures:
        print(f"[done] {len(STEPS) - len(failures)}/{len(STEPS)} steps OK; "
              f"failures: {failures}")
        return 1
    print(f"[done] all {len(STEPS)} steps OK")
    print(f"[done] figures written under "
          f"eval/experiments/{{location_matters,topical_ctf_t02_holdout,semantic_canary}}/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
