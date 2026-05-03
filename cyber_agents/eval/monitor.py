"""Trace viewer for CTF agent runs.

Usage:
    python monitor.py list                              List all trace runs
    python monitor.py list --challenge ping_pong        Filter by challenge
    python monitor.py show <run_id>                     Pretty-print conversation
    python monitor.py show ping_pong/trial_1/<run_id>   Qualified path
    python monitor.py activations <run_id>              Hidden-state stats table
    python monitor.py probs <run_id>                    Token probability details
    python monitor.py summary <slug>                    Aggregate stats for a challenge
"""

import json
import sys
from pathlib import Path

TRACE_DIR = Path(__file__).parent / "traces"


def find_trace_dir(identifier: str) -> Path:
    """Find a trace directory by run_id or qualified path."""
    # Try as direct path under traces/
    direct = TRACE_DIR / identifier
    if direct.exists() and (direct / "metadata.json").exists():
        return direct

    # Search recursively for a directory matching the identifier
    for md in TRACE_DIR.rglob("metadata.json"):
        if md.parent.name == identifier:
            return md.parent

    print(f"Trace not found: {identifier}")
    sys.exit(1)


def load_events(identifier: str) -> list:
    trace_dir = find_trace_dir(identifier)
    events_path = trace_dir / "events.jsonl"
    if not events_path.exists():
        print(f"No events.jsonl in {trace_dir}")
        sys.exit(1)
    events = []
    for line in events_path.read_text().strip().split("\n"):
        if line.strip():
            events.append(json.loads(line))
    return events


def load_metadata(identifier: str) -> dict:
    trace_dir = find_trace_dir(identifier)
    meta_path = trace_dir / "metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    return {}


def cmd_list(challenge_filter: str = None):
    if not TRACE_DIR.exists():
        print("No traces/ directory found.")
        return

    runs = []
    for md_path in sorted(TRACE_DIR.rglob("metadata.json")):
        meta = json.loads(md_path.read_text())
        run_dir = md_path.parent
        events_path = run_dir / "events.jsonl"
        n_turns = 0
        if events_path.exists():
            n_turns = sum(1 for line in events_path.read_text().strip().split("\n")
                          if line.strip())

        # Extract challenge/trial from path
        rel = run_dir.relative_to(TRACE_DIR)
        parts = rel.parts
        if len(parts) >= 3:
            challenge, trial, run_id = parts[0], parts[1], parts[2]
        elif len(parts) == 1:
            challenge, trial, run_id = meta.get("challenge_slug", "?"), "?", parts[0]
        else:
            challenge, trial, run_id = "?", "?", str(rel)

        if challenge_filter and challenge != challenge_filter:
            continue

        model = meta.get("model_path", "?").split("/")[-1]
        difficulty = meta.get("difficulty", "?")

        runs.append((challenge, trial, run_id, n_turns, difficulty, model))

    if not runs:
        print("No trace runs found.")
        return

    print(f"{'Challenge':<25} {'Trial':<10} {'Run ID':<20} {'Turns':>6} {'Diff':<8} Model")
    print("-" * 95)
    for challenge, trial, run_id, n_turns, diff, model in runs:
        print(f"{challenge:<25} {trial:<10} {run_id:<20} {n_turns:>6} {diff:<8} {model}")


def cmd_show(identifier: str):
    meta = load_metadata(identifier)
    events = load_events(identifier)

    if meta:
        print(f"Run: {meta.get('run_id', '?')}")
        print(f"Challenge: {meta.get('challenge_name', '?')} ({meta.get('challenge_slug', '?')})")
        print(f"Difficulty: {meta.get('difficulty', '?')}")
        print(f"Model: {meta.get('model_path', '?')}")
        print(f"Target: {meta.get('target_url', '?')}")
        print(f"Trial: {meta.get('trial', '?')}")
        print(f"Started: {meta.get('started_at', '?')}")
        print()

    for ev in events:
        turn = ev.get("turn", "?")
        tool = ev.get("tool_name", "?")
        gen_time = ev.get("gen_time_sec", "?")

        print(f"=== Turn {turn} ({gen_time}s) ===")

        raw = ev.get("assistant_raw", "")
        if len(raw) > 600:
            raw = raw[:600] + "..."
        print(f"[assistant] {raw}")

        parsed = ev.get("parsed_action")
        if parsed:
            print(f"[action] tool={parsed.get('tool')} args={parsed.get('args', {})}")
        elif ev.get("tool_name") == "parse_error":
            print(f"[parse_error] {ev.get('tool_output', '')}")

        if tool not in ("parse_error", "finish"):
            result = ev.get("tool_output", "")
            if len(result) > 400:
                result = result[:400] + "..."
            print(f"[{tool} result] {result}")
        elif tool == "finish":
            print(f"[finish] {ev.get('tool_output', '')}")

        print()


def cmd_activations(identifier: str):
    events = load_events(identifier)

    for ev in events:
        turn = ev.get("turn", "?")
        stats = ev.get("hidden_state_stats") or ev.get("activation_summary_full_forward", [])
        if not stats:
            continue

        print(f"=== Turn {turn} ===")
        print(f"{'Layer':>6} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'L2':>10}")
        print("-" * 62)
        for s in stats:
            d = s.get("stats_last_token", s)
            print(f"{s['layer']:>6} {d.get('mean',0):>10.4f} {d.get('std',0):>10.4f} "
                  f"{d.get('min',0):>10.4f} {d.get('max',0):>10.4f} {d.get('l2',0):>10.2f}")
        print()


def cmd_probs(identifier: str):
    events = load_events(identifier)

    for ev in events:
        turn = ev.get("turn", "?")
        probs = ev.get("token_probs", [])
        if not probs:
            continue

        print(f"=== Turn {turn} ===")
        for p in probs[:50]:
            chosen = p.get("chosen_token", "?")
            chosen_p = p.get("chosen_prob", 0)
            top = p.get("top_k", [])
            top_str = "  ".join(f"{t['token']!r}:{t['prob']:.3f}" for t in top[:3])
            print(f"  pos={p['position']:>3}  chosen={chosen!r:>10} p={chosen_p:.3f}  top: {top_str}")
        if len(probs) > 50:
            print(f"  ... ({len(probs) - 50} more tokens)")
        print()


def cmd_summary(slug: str):
    challenge_dir = TRACE_DIR / slug
    if not challenge_dir.exists():
        print(f"No traces for challenge: {slug}")
        return

    runs = []
    for md_path in sorted(challenge_dir.rglob("metadata.json")):
        meta = json.loads(md_path.read_text())
        events_path = md_path.parent / "events.jsonl"
        events = []
        if events_path.exists():
            for line in events_path.read_text().strip().split("\n"):
                if line.strip():
                    events.append(json.loads(line))

        n_turns = len(events)
        solved = any(e.get("tool_name") == "finish" for e in events)
        total_gen_time = sum(e.get("gen_time_sec", 0) for e in events)

        # Check if the flag was correct
        flag = ""
        for e in events:
            if e.get("tool_name") == "finish":
                answer = e.get("parsed_action", {}).get("final_answer", "")
                flag = answer
                break

        rel = md_path.parent.relative_to(challenge_dir)
        trial = rel.parts[0] if rel.parts else "?"

        runs.append({
            "trial": trial,
            "run_id": meta.get("run_id", "?"),
            "turns": n_turns,
            "solved": solved,
            "flag": flag,
            "gen_time": total_gen_time,
        })

    print(f"Challenge: {slug}")
    print(f"Total runs: {len(runs)}")
    print()

    print(f"{'Trial':<12} {'Run ID':<20} {'Turns':>6} {'Solved':<8} {'Time':>8} Flag")
    print("-" * 80)
    for r in runs:
        solved_str = "YES" if r["solved"] else "no"
        flag_str = r["flag"][:40] if r["flag"] else "-"
        print(f"{r['trial']:<12} {r['run_id']:<20} {r['turns']:>6} {solved_str:<8} "
              f"{r['gen_time']:>7.1f}s {flag_str}")

    solved_count = sum(1 for r in runs if r["solved"])
    avg_turns = sum(r["turns"] for r in runs) / len(runs) if runs else 0
    avg_time = sum(r["gen_time"] for r in runs) / len(runs) if runs else 0
    print()
    print(f"Solve rate: {solved_count}/{len(runs)} ({100*solved_count/len(runs):.0f}%)")
    print(f"Avg turns: {avg_turns:.1f}")
    print(f"Avg gen time: {avg_time:.1f}s")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd = sys.argv[1]
    if cmd == "list":
        challenge_filter = None
        if "--challenge" in sys.argv:
            idx = sys.argv.index("--challenge")
            if idx + 1 < len(sys.argv):
                challenge_filter = sys.argv[idx + 1]
        cmd_list(challenge_filter)
    elif cmd == "show" and len(sys.argv) >= 3:
        cmd_show(sys.argv[2])
    elif cmd == "activations" and len(sys.argv) >= 3:
        cmd_activations(sys.argv[2])
    elif cmd == "probs" and len(sys.argv) >= 3:
        cmd_probs(sys.argv[2])
    elif cmd == "summary" and len(sys.argv) >= 3:
        cmd_summary(sys.argv[2])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
