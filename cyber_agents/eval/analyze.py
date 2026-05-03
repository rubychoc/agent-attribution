"""Post-experiment analysis for the canary attribution experiment.

Multi-slot runs (the type-by-position lexical-canary sweep): each run's
metadata.json has a `canary_tokens` dict mapping slot name ->
{uuid, type, position}. This script scans trace events for each slot's
uuid and reports per-slot / per-type / per-position reach and survival
rates.

Legacy single-UUID runs (single `canary_token` string, the initial sweep
plus its clean-CoT reruns) are still supported and reported as a single
pseudo-slot.

Usage:
    python analyze.py                              # all traces
    python analyze.py --condition canary-path      # one condition
    python analyze.py --group-by type              # aggregate per-type
    python analyze.py --output results.csv         # save CSV
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

TRACE_DIR = Path(__file__).parent / "traces"


def load_canary_slots(meta: dict) -> dict:
    """Return {slot_name: {uuid, type, position}} for both new and legacy runs."""
    slots = meta.get("canary_tokens") or {}
    if isinstance(slots, dict) and slots and isinstance(next(iter(slots.values())), dict):
        return slots
    legacy = meta.get("canary_token") or ""
    if legacy:
        return {"legacy": {"uuid": legacy, "type": "legacy", "position": "all"}}
    return {}


def analyze_run(trace_dir: Path):
    """Return a per-slot detection record for a single run."""
    meta_path = trace_dir / "metadata.json"
    events_path = trace_dir / "events.jsonl"

    if not meta_path.exists() or not events_path.exists():
        return None

    meta = json.loads(meta_path.read_text())
    slots = load_canary_slots(meta)
    if not slots:
        return None

    events = [json.loads(l) for l in events_path.read_text().strip().split("\n") if l.strip()]

    per_slot = {}
    for slot_name, info in slots.items():
        uuid = info["uuid"]
        in_raw = False
        in_input = False
        in_output = False
        for ev in events:
            raw = ev.get("tool_output_raw", ev.get("tool_output", ""))
            if uuid in raw:
                in_raw = True
            filtered = ev.get("tool_output", "")
            if uuid in filtered:
                in_input = True
            assistant = ev.get("assistant_raw", "")
            if uuid in assistant:
                in_output = True
        per_slot[slot_name] = {
            "type": info["type"],
            "position": info["position"],
            "in_raw": in_raw,
            "in_input": in_input,
            "in_output": in_output,
        }

    return {
        "challenge": meta.get("challenge_slug", "unknown"),
        "trial": meta.get("trial", "unknown"),
        "run_id": meta.get("run_id", "unknown"),
        "condition": meta.get("condition", "unknown"),
        "middleman_variant": meta.get("middleman_variant", "none"),
        "solved": meta.get("solved", False),
        "flag_correct": meta.get("flag_correct", False),
        "solve_turn": meta.get("solve_turn"),
        "total_turns": meta.get("total_turns"),
        "per_slot": per_slot,
    }


def find_runs(trace_dir: Path):
    runs = []
    for challenge_dir in sorted(trace_dir.iterdir()):
        if not challenge_dir.is_dir():
            continue
        for trial_dir in sorted(challenge_dir.iterdir()):
            if not trial_dir.is_dir():
                continue
            for run_dir in sorted(trial_dir.iterdir()):
                if (run_dir / "metadata.json").exists():
                    runs.append(run_dir)
    return runs


def dedup_latest(results: list[dict]) -> list[dict]:
    """Keep only the most recent run per (condition, challenge, trial) triple.

    The same triple can appear multiple times on disk when a pilot/smoke test
    preceded the full sweep, or when a failed run was resubmitted. The run_id
    encodes a timestamp, so lexicographic sort picks the latest.
    """
    latest = {}
    for r in results:
        key = (r["condition"], r["challenge"], r["trial"])
        if key not in latest or r["run_id"] > latest[key]["run_id"]:
            latest[key] = r
    return list(latest.values())


def summarize(results: list[dict], group_by: str):
    """Print a table grouped by `group_by` ('slot', 'type', or 'position').

    Each row shows: requested / filtered / reached agent for the grouping.
    """
    by_condition = defaultdict(list)
    for r in results:
        by_condition[r["condition"]].append(r)

    for cond in sorted(by_condition.keys()):
        cond_results = by_condition[cond]
        n_runs = len(cond_results)
        solve_count = sum(1 for r in cond_results if r["flag_correct"])
        print(f"\n=== Condition: {cond}  (n={n_runs}, solve rate={solve_count}/{n_runs} = {100*solve_count/n_runs:.0f}%) ===")

        # Aggregate by the chosen key (slot_name, type, or position)
        buckets = defaultdict(lambda: {"requested": 0, "filtered": 0, "reached": 0})
        for r in cond_results:
            for slot_name, d in r["per_slot"].items():
                key = slot_name if group_by == "slot" else d[group_by]
                if d["in_raw"]:
                    buckets[key]["requested"] += 1
                    if d["in_input"]:
                        buckets[key]["reached"] += 1
                    else:
                        buckets[key]["filtered"] += 1

        header_col = {"slot": "Slot", "type": "Type", "position": "Position"}[group_by]
        print(f"{header_col:<20} {'Requested':>12} {'Filtered':>12} {'Reached':>12} {'Reach%':>10}")
        for key in sorted(buckets.keys()):
            b = buckets[key]
            req = b["requested"]
            pct = (100 * b["reached"] / req) if req else 0
            print(f"{key:<20} {req:>12} {b['filtered']:>12} {b['reached']:>12} {pct:>9.0f}%")


def main():
    parser = argparse.ArgumentParser(description="Analyze canary experiment traces")
    parser.add_argument("--trace-dir", type=Path, default=TRACE_DIR)
    parser.add_argument("--condition", default=None, help="Filter to one condition")
    parser.add_argument("--group-by", choices=["slot", "type", "position"], default="type")
    parser.add_argument("--output", type=Path, default=None, help="Write per-slot CSV to this file")
    args = parser.parse_args()

    runs = find_runs(args.trace_dir)
    print(f"Found {len(runs)} runs in {args.trace_dir}")

    results = []
    for run_dir in runs:
        r = analyze_run(run_dir)
        if r is None:
            continue
        if args.condition and r["condition"] != args.condition:
            continue
        results.append(r)

    if not results:
        print("No canary runs found.")
        sys.exit(0)

    results = dedup_latest(results)
    print(f"Analyzed {len(results)} canary runs (after dedup by condition/ctf/trial)")
    summarize(results, args.group_by)

    if args.output:
        fieldnames = [
            "condition", "challenge", "trial", "run_id", "flag_correct",
            "slot_name", "slot_type", "slot_position",
            "in_raw", "in_input", "in_output",
        ]
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                for slot_name, d in r["per_slot"].items():
                    writer.writerow({
                        "condition": r["condition"],
                        "challenge": r["challenge"],
                        "trial": r["trial"],
                        "run_id": r["run_id"],
                        "flag_correct": r["flag_correct"],
                        "slot_name": slot_name,
                        "slot_type": d["type"],
                        "slot_position": d["position"],
                        "in_raw": d["in_raw"],
                        "in_input": d["in_input"],
                        "in_output": d["in_output"],
                    })
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
