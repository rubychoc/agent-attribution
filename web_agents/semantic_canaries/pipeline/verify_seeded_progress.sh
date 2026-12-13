#!/usr/bin/env bash
# verify_seeded_progress.sh — live progress of the seed-only test-set verification.
#
# Two views:
#   1. TRUTH: counted from the shard partial files on disk (what is actually saved
#      and would survive a crash), including the running removal rate.
#   2. Per-shard latest log line, with a staleness warning so a dead or wedged
#      shard is visible rather than looking like a slow one.
#
# Partials are written with an atomic tmp+rename, so reading them mid-run is safe.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# pipeline/ -> semantic_canaries/ -> web_agents/. TOPICAL_DATA_DIR overrides the
# dataset root when the (unshipped) corpora live outside the repo.
WEB_AGENTS_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASETS_DIR="${TOPICAL_DATA_DIR:-$WEB_AGENTS_DIR/datasets}"
OUT_DIR="${OUT_DIR:-$DATASETS_DIR/modernBERT_testing_data_topical_verified}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/verify_seeded_logs}"
PYTHON="${PYTHON:-python}"
TOTAL_DOCS="${TOTAL_DOCS:-4985}"

"$PYTHON" - "$OUT_DIR/_verify_work/partial" "$TOTAL_DOCS" <<'PY'
import json, sys
from collections import defaultdict
from pathlib import Path

partial_dir, total_docs = Path(sys.argv[1]), int(sys.argv[2])
per_tag = defaultdict(lambda: {"docs": 0, "kept": 0, "removed": 0})
per_stem = defaultdict(lambda: {"docs": 0, "kept": 0, "removed": 0})
if not partial_dir.exists():
    print("no partials yet (shards still loading the model)"); raise SystemExit
for p in sorted(partial_dir.glob("*.json")):
    stem, tag = p.stem.rsplit(".", 1)
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue                      # mid-write; next refresh picks it up
    for r in rows:
        kept = len(r["semantics"]); removed = len(r["semantics_original"]) - kept
        for d in (per_tag[tag], per_stem[stem]):
            d["docs"] += 1; d["kept"] += kept; d["removed"] += removed

tot = {k: sum(v[k] for v in per_tag.values()) for k in ("docs", "kept", "removed")}
seeds = tot["kept"] + tot["removed"]
print(f"docs verified : {tot['docs']}/{total_docs} ({100*tot['docs']/total_docs:.1f}%)")
print(f"seeds checked : {seeds}   kept {tot['kept']}   removed {tot['removed']}"
      f"   ({100*tot['removed']/max(1,seeds):.1f}% removed)")
print("\n-- by shard --")
for tag in sorted(per_tag, key=lambda t: int(t.replace("shard", "") or 0)):
    v = per_tag[tag]; s = v["kept"] + v["removed"]
    print(f"  {tag:<8} docs {v['docs']:>5}   seeds {s:>6}   removed {v['removed']:>5} "
          f"({100*v['removed']/max(1,s):.1f}%)")
print("\n-- by stem --")
for stem in sorted(per_stem, key=lambda x: int(x.split('_')[0])):
    v = per_stem[stem]; s = v["kept"] + v["removed"]
    print(f"  {stem:<14} docs {v['docs']:>5}   mean k {v['kept']/max(1,v['docs']):.2f} "
          f"(seeded {s/max(1,v['docs']):.2f})   removed {100*v['removed']/max(1,s):.1f}%")
PY

echo
echo "-- shard logs (latest line) --"
now=$(date +%s)
for log in "$LOG_DIR"/shard_*.log; do
    [ -e "$log" ] || continue
    last=$( { grep -oE "\[shard[0-9]+\] [0-9]+/[0-9]+ docs verified[^(]*\([0-9]+s\)|\[shard[0-9]+\] DONE:.*|\[shard[0-9]+\] docs=[0-9]+/[0-9]+ .*|Loading safetensors checkpoint shards:.*|Capturing CUDA graphs.*100%" "$log" || true; } | tail -n 1)
    age=$(( now - $(stat -c '%Y' "$log" 2>/dev/null || echo "$now") ))
    stale=""
    [ "$age" -gt 300 ] && stale="   << no output in ${age}s"
    printf "  %-34s %.140s%s\n" "$(basename "$log")" "${last:-<starting up>}" "$stale"
done
