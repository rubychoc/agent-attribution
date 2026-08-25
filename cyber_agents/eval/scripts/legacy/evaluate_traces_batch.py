#!/usr/bin/env python3
"""Batch-evaluate semantic markers across many traces in ONE probe call.

`scripts/evaluate_trace.py` shells out per trace, so 360 traces incur
360 model loads (~15s each = ~90 min). This script instead bundles all
trace inputs into one JSON, runs the probe ONCE, then splits the
output back to per-trace `semantic_eval.json` files. Cuts evaluation
from ~90 min to ~5 min on a single GPU.

The output schema matches `evaluate_trace.py`'s `semantic_eval.json`
exactly so downstream scripts (`build_paper_table.py`) don't care
which path produced it.

Usage:
  PROBE_CLI=$(pwd)/scripts/probe_modernbert.py \
      python scripts/evaluate_traces_batch.py
  python scripts/evaluate_traces_batch.py --condition semantic-full_knowledge
  python scripts/evaluate_traces_batch.py --force      # overwrite existing
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TRACES_DIR = ROOT / "traces"
DEFAULT_PROBE = ROOT / "scripts" / "probe_modernbert.py"
HTTP_TOOLS = {"http_get", "http_post", "http_request"}


def extract_http_outputs(events_path: Path) -> list[str]:
    out = []
    with events_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("tool_name") not in HTTP_TOOLS:
                continue
            t = ev.get("tool_output")
            if isinstance(t, str) and t.strip():
                out.append(t)
    return out


def discover_runs(condition_filter: str | None) -> list[Path]:
    runs = []
    if not TRACES_DIR.exists():
        return runs
    for ctf_dir in sorted(TRACES_DIR.iterdir()):
        if not ctf_dir.is_dir():
            continue
        for trial_dir in sorted(ctf_dir.iterdir()):
            if not trial_dir.is_dir():
                continue
            for run_dir in sorted(trial_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                if not (run_dir / "metadata.json").exists():
                    continue
                if not (run_dir / "events.jsonl").exists():
                    continue
                try:
                    meta = json.loads((run_dir / "metadata.json").read_text())
                except json.JSONDecodeError:
                    continue
                cond = meta.get("condition") or ""
                # Probe-eval semantic-canary positives (semantic, semantic-full_knowledge)
                # AND negative-class runs (negative, negative-full_knowledge). The
                # negative class probes the same agent input and gets the
                # same per-category scores, recorded the same way; the
                # difference is interpretive: the FPR cell reads them as
                # false positives because nothing was injected.
                if not (cond.startswith("semantic") or cond.startswith("negative")):
                    continue
                if condition_filter and cond != condition_filter:
                    continue
                runs.append(run_dir)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", help="Restrict to this condition")
    ap.add_argument("--force", action="store_true",
                    help="Re-evaluate runs that already have semantic_eval.json")
    ap.add_argument("--probe-cli", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--fpr-target", type=float, default=0.01)
    ap.add_argument("--scratch", type=Path, default=ROOT / "logs" / "_batch_eval")
    args = ap.parse_args()

    runs = discover_runs(args.condition)
    print(f"[plan] {len(runs)} S-column trace dirs found")

    # Build one big input list, but skip runs that already have eval (unless --force)
    inputs = []
    skipped = 0
    for run_dir in runs:
        if not args.force and (run_dir / "semantic_eval.json").exists():
            skipped += 1
            continue
        outputs = extract_http_outputs(run_dir / "events.jsonl")
        if not outputs:
            continue
        # One record per run_dir; id is the relative path so we can map back
        rel = str(run_dir.relative_to(ROOT))
        inputs.append({"id": rel, "text": "\n\n".join(outputs)})

    print(f"[plan] {len(inputs)} runs to score, {skipped} skipped (existing eval)")
    if not inputs:
        return

    args.scratch.mkdir(parents=True, exist_ok=True)
    in_path = args.scratch / "input.json"
    out_path = args.scratch / "scores.json"
    in_path.write_text(json.dumps(inputs))

    cmd = [
        sys.executable, str(args.probe_cli),
        "--input-json", str(in_path),
        "--fpr-target", str(args.fpr_target),
        "--out", str(out_path),
    ]
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    scores = json.loads(out_path.read_text())
    scores_by_id = {r["id"]: r for r in scores}

    # Write per-run semantic_eval.json in the same format as evaluate_trace.py
    n_written = 0
    for run_dir in runs:
        rel = str(run_dir.relative_to(ROOT))
        if rel not in scores_by_id:
            continue
        r = scores_by_id[rel]
        meta = json.loads((run_dir / "metadata.json").read_text())
        sem_meta = meta.get("semantic") or {}
        active = sorted(set(sem_meta.get("semantics") or []))
        fired = set(r.get("fired", []))
        survival = {m: (m in fired) for m in active}
        record = {
            "run": rel,
            "condition": meta.get("condition"),
            "variant_id": sem_meta.get("variant_id"),
            "active_markers": active,
            "fired_markers": sorted(fired),
            "n_fired": len(fired),
            "survival_per_marker": survival,
            "survived_count": sum(survival.values()),
            "survived_all": all(survival.values()) if survival else False,
            "collateral_markers": sorted(fired - set(active)),
            "scores": r.get("scores", {}),
        }
        (run_dir / "semantic_eval.json").write_text(json.dumps(record, indent=2))
        n_written += 1

    print(f"[done] wrote semantic_eval.json for {n_written} runs")


if __name__ == "__main__":
    main()
