#!/usr/bin/env python3
"""Reproduce the paper figures and tables from the shipped data bundle.

This is the Tier (a) entry point: ingests the per-trace probe outputs
under dataset/traces/ and the checked-in CSVs under
eval/experiments/{location_matters,semantic_canary}/data/, and runs the
plotting + aggregation scripts to (re)generate every paper figure.

Required: dataset/traces/, dataset/variants/, and the per-experiment data
directories. None of the scripts here load the probe checkpoint or
contact any external service.

Run from cyber/:
    python reproduce.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "eval" / "scripts"


STEPS = [
    ("location-matters figure",
     [sys.executable, str(SCRIPTS / "plot_location_matters.py")]),
    ("per-category survival CSVs + figures",
     [sys.executable, str(SCRIPTS / "analyze_per_category.py")]),
    ("m-of-K detection curves",
     [sys.executable, str(SCRIPTS / "build_fig_m_curves_k5.py")]),
    ("main paper table",
     [sys.executable, str(SCRIPTS / "build_paper_table.py")]),
    ("per-property ROC + headline table",
     [sys.executable, str(SCRIPTS / "build_headline_figure.py")]),
    ("check paper claims against data",
     [sys.executable, str(SCRIPTS / "check_paper_claims.py")]),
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
          f"eval/experiments/{{location_matters,semantic_canary}}/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
