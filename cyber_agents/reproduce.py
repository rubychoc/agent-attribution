#!/usr/bin/env python3
"""Reproduce the paper figures and tables from the shipped data bundle.

This is the Tier (a) entry point. It runs the topical (28-property)
pipeline, which is what every cyber semantic-canary number and figure
in the paper comes from, plus the lexical-canary location ablation.

Required: eval/topical_runs_t02.json, eval/topical_negatives_t02.json,
and the per-experiment data directories. None of the scripts here load
the probe checkpoint or contact any external service.

Run from cyber/:
    python reproduce.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "eval" / "scripts"
TOPICAL_SCRIPTS = SCRIPTS / "topical"
SHARED_SCRIPTS = SCRIPTS / "shared"


TOPICAL = ROOT / "eval" / "experiments" / "topical_ctf_t02_holdout"

STEPS = [
    ("location-matters figure (lexical, in the paper)",
     [sys.executable, str(SHARED_SCRIPTS / "plot_location_matters.py")]),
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
      "--plot", str(TOPICAL / "figures" / "fig_ctf_roc")]),
    ("topical paper panels (fig_ctf_knowledge, fig_ctf_utility, fig_ctf_fullknowledge, fig_ctf_rephrase)",
     [sys.executable, str(TOPICAL_SCRIPTS / "plot_topical_ctf.py"),
      "--results", str(TOPICAL), "--out", str(TOPICAL / "figures"),
      "--paper-k", "7", "5"]),
    ("check paper claims against data (topical, in the paper)",
     [sys.executable, str(TOPICAL_SCRIPTS / "check_paper_claims_t02.py")]),
]


def check_data_present() -> None:
    for name in ("topical_runs_t02.json", "topical_negatives_t02.json",
                 "ctf_holdout.json", "ctf_thresholds_t02.json"):
        p = ROOT / "eval" / name
        if not p.exists():
            raise SystemExit(
                f"missing eval/{name}. This caches the topical (28-property) "
                f"pipeline's per-label scores, which is what the paper's "
                f"cyber semantic-canary numbers come from."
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
          f"eval/experiments/{{location_matters,topical_ctf_t02_holdout}}/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
