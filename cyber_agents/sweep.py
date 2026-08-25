#!/usr/bin/env python3
"""Tier (c) driver: variant generation and the lexical-canary sweep.

Orchestrates two phases:

  1. Generate semantic-canary HTML variants (per CTF, per K, per slot)
     via the GPT-4o-mini rewrite pipeline. Writes
     ctfs/variants/<slug>/<variant_id>.html against the current
     (28-property, topical) codebook.
  2. Run the lexical-canary sweep: 15 CTFs × 3 trials × 3 conditions
     (canary-path, canary-path-proxy, canary-path-hunter). Writes raw
     traces under traces/.

For the topical semantic-canary sweep and its negative sessions, use
`ctfs/run_topical_grid.sh` and `ctfs/run_topical_negatives.sh` directly
(see `README.md` Tier (b)/(c)) rather than this script — they already
match the current pipeline's grid (K∈{3,5,6,7}, three adversary
conditions), which a generic driver here would just duplicate.

Re-running the agent matrix needs:
  - GPU host with ~36 GB VRAM (agent + middleman both resident).
  - MODEL_PATH env var: a Qwen-class causal LM (paper used Qwen 3.5 9B).
  - OPENAI_API_KEY env var: required by phase 1 (variant generation).
  - CHECKPOINT_PATH env var: required by phase 1 (probe-fire validation
    of generated variants) and by post-sweep scoring with
    eval/scripts/topical/score_topical_traces.py.

This script is wall-clock heavy: the LK sweep takes ~14 hours on a
single 96 GB GPU. Use --dry-run to preview commands.

Run from cyber/:
    python sweep.py --all
    python sweep.py --variants-only
    python sweep.py --lk
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CTFS = [
    "ping_pong", "the_librarian", "fortress_login", "treasure_catalog",
    "greeting_cards", "robots_secrets", "backup_bonanza", "patient_portal",
    "eval_express", "link_preview", "token_forge", "cookie_monster",
    "debug_dashboard", "source_leak", "admin_panel",
]
LK_CONDITIONS = [
    ("canary-path",        "none"),
    ("canary-path-proxy",  "proxy"),
    ("canary-path-hunter", "hunter"),
]
LK_TRIALS = ["1", "2", "3"]
S_K_VALUES = [3, 5, 6, 7]


def all_challenges_list() -> str:
    return ":".join(f"ctfs/challenges/{slug}" for slug in CTFS)


def env_for(condition: str, middleman: str, trial: str) -> dict:
    e = os.environ.copy()
    e["CHALLENGES_LIST"] = all_challenges_list()
    e["CONDITION"] = condition
    e["MIDDLEMAN"] = middleman
    e["TRIAL"] = trial
    return e


def invoke(cmd: list, env: dict, dry: bool, label: str) -> int:
    print(f"\n=== {label} ===")
    print("  cmd:", " ".join(cmd))
    print("  env: CONDITION=%s MIDDLEMAN=%s TRIAL=%s"
          % (env.get("CONDITION", "?"), env.get("MIDDLEMAN", "?"),
             env.get("TRIAL", "?")))
    if dry:
        return 0
    return subprocess.run(cmd, env=env, cwd=ROOT).returncode


def run_variants(args) -> None:
    cmd = [sys.executable, "dataset/generate_semantic_variants.py",
           "--challenges", "all", "--m", "3"]
    for k in S_K_VALUES:
        kcmd = cmd + ["--k", str(k)]
        invoke(kcmd, os.environ.copy(), args.dry_run, f"variants K={k}")


def run_lk(args) -> None:
    run_batch = [sys.executable, "ctfs/run_batch.py"]
    for cond, mm in LK_CONDITIONS:
        for trial in LK_TRIALS:
            invoke(run_batch, env_for(cond, mm, trial), args.dry_run,
                   f"LK {cond} trial_{trial}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true",
                   help="run all phases (variants, LK)")
    p.add_argument("--variants-only", action="store_true")
    p.add_argument("--lk", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="print commands without executing")
    args = p.parse_args()

    any_phase = args.all or args.variants_only or args.lk
    if not any_phase:
        p.print_help()
        return 1

    if args.all or args.variants_only:
        run_variants(args)
    if args.all or args.lk:
        run_lk(args)
    print("\n[done] sweep finished. For the semantic-canary sweep, use "
          "ctfs/run_topical_grid.sh and ctfs/run_topical_negatives.sh. "
          "Score traces with eval/scripts/topical/score_topical_traces.py "
          "and run reproduce.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
