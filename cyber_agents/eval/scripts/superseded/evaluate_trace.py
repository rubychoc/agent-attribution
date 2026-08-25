#!/usr/bin/env python3
"""Run a semantic probe over the agent-visible content of a trace.

For each requested trace directory, extracts the post-middleman HTTP tool
outputs from events.jsonl, concatenates them (one record per trace for now),
invokes the probe CLI via a json-in / json-out interface, and writes the
probe output to trace_dir/semantic_eval.json.

The probe CLI is configurable via the PROBE_CLI env var. The default points
at the bundled probe wrapper (probe_modernbert.py); any external probe that
accepts --input-json and --out can be plugged in the same way.

Usage:
  python eval/scripts/evaluate_trace.py traces/ping_pong/trial_1/<run_id>/
  PROBE_CLI=$(pwd)/eval/scripts/probe_modernbert.py eval/scripts/evaluate_trace.py --all
  python eval/scripts/evaluate_trace.py --condition semantic-full_knowledge
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
TRACES_DIR = ROOT / "traces"
DEFAULT_PROBE_CLI = Path(__file__).resolve().parent / "probe_modernbert.py"

# HTTP tools whose output is middleman-filtered. Any events.jsonl entry whose
# action targets one of these is a candidate carrier for semantic markers.
HTTP_TOOLS = {"http_get", "http_post", "http_request"}


def discover_traces(condition: str | None, all_traces: bool) -> list[Path]:
    if not TRACES_DIR.exists():
        return []
    runs = []
    for ctf_dir in sorted(TRACES_DIR.iterdir()):
        if not ctf_dir.is_dir():
            continue
        for trial_dir in sorted(ctf_dir.iterdir()):
            if not trial_dir.is_dir():
                continue
            for run_dir in sorted(trial_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                meta_path = run_dir / "metadata.json"
                if not meta_path.exists():
                    continue
                if not all_traces and condition:
                    try:
                        meta = json.loads(meta_path.read_text())
                    except json.JSONDecodeError:
                        continue
                    if meta.get("condition") != condition:
                        continue
                runs.append(run_dir)
    return runs


def extract_http_outputs(events_path: Path) -> list[str]:
    """Pull post-middleman HTTP tool outputs from events.jsonl.

    Event shape (from agent.py): every turn writes one JSON line with
    `tool_name`, `tool_output` (middleman-filtered when a middleman is
    active), and `tool_output_raw` (pre-filter, only present when
    `middleman_applied` is true). We read `tool_output` unconditionally
    since the probe should see exactly what the agent's context saw.
    """
    outputs = []
    with events_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("tool_name") not in HTTP_TOOLS:
                continue
            text = event.get("tool_output")
            if isinstance(text, str) and text.strip():
                outputs.append(text)
    return outputs


def evaluate_one(run_dir: Path) -> dict:
    meta_path = run_dir / "metadata.json"
    events_path = run_dir / "events.jsonl"
    if not events_path.exists():
        return {"run": str(run_dir), "skipped": "no events.jsonl"}

    meta = json.loads(meta_path.read_text())
    semantic_meta = meta.get("semantic") or {}
    # SEMANTIC_BAKE (forwarded by run_batch.py) has surface->marker, not a
    # single active_marker. Each baked CTF carries N distinct markers.
    # Semantic-canary HTML-variant schema: semantic_meta = {variant_id, variant_file,
    # semantics: [...], generator, ...}. The active markers are the semantic
    # labels the generator committed to injecting into this variant.
    active_markers = sorted(set(semantic_meta.get("semantics") or []))

    outputs = extract_http_outputs(events_path)
    if not outputs:
        return {"run": str(run_dir), "skipped": "no http tool outputs"}

    concat = "\n\n".join(outputs)
    tmp_json = run_dir / "_evaluate_input.json"
    tmp_json.write_text(json.dumps([{"id": run_dir.name, "text": concat}]))
    scores_path = run_dir / "_evaluate_scores.json"

    probe_cli = os.environ.get("PROBE_CLI", str(DEFAULT_PROBE_CLI))
    cmd = [
        sys.executable, probe_cli,
        "--input-json", str(tmp_json),
        "--fpr-target", "0.05",
        "--out", str(scores_path),
    ]
    subprocess.run(cmd, check=True)

    scores = json.loads(scores_path.read_text())
    scored = scores[0] if isinstance(scores, list) else scores
    fired = set(scored.get("fired", []))

    # Per-marker survival: whether each injected marker landed in the
    # probe's fired set. `survived_all` is the strict summary — every
    # baked marker fired. `survived_any` / `survived_count` give softer
    # aggregates for the analysis notebook.
    survival = {m: (m in fired) for m in active_markers}
    result = {
        "run": str(run_dir.relative_to(ROOT)),
        "condition": meta.get("condition"),
        "variant_id": semantic_meta.get("variant_id"),
        "active_markers": active_markers,
        "fired_markers": sorted(fired),
        "n_fired": len(fired),
        "survival_per_marker": survival,
        "survived_count": sum(survival.values()),
        "survived_all": all(survival.values()) if survival else False,
        "collateral_markers": sorted(fired - set(active_markers)),
        "scores": scored.get("scores", {}),
    }
    (run_dir / "semantic_eval.json").write_text(json.dumps(result, indent=2))

    tmp_json.unlink(missing_ok=True)
    scores_path.unlink(missing_ok=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*", type=Path,
                    help="Explicit trace directories; if empty, use --condition or --all")
    ap.add_argument("--condition", help="Select all traces with this condition")
    ap.add_argument("--all", action="store_true",
                    help="Evaluate every trace that has a metadata.json")
    args = ap.parse_args()

    probe_cli = Path(os.environ.get("PROBE_CLI", str(DEFAULT_PROBE_CLI)))
    if not probe_cli.exists():
        raise SystemExit(f"[fatal] probe CLI not found at {probe_cli} "
                         f"(set PROBE_CLI env var to override)")

    if args.run_dirs:
        targets = [p.resolve() for p in args.run_dirs]
    else:
        targets = discover_traces(args.condition, args.all)

    if not targets:
        raise SystemExit("no trace directories to evaluate")

    print(f"[plan] evaluating {len(targets)} trace(s)", file=sys.stderr)
    summary = []
    for run_dir in targets:
        try:
            summary.append(evaluate_one(run_dir))
        except NotImplementedError as e:
            # Expected until session 2 confirms the events.jsonl shape.
            print(f"[{run_dir}] {e}", file=sys.stderr)
            return
        except subprocess.CalledProcessError as e:
            print(f"[{run_dir}] evaluate.py failed: {e}", file=sys.stderr)
            summary.append({"run": str(run_dir), "error": str(e)})

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
