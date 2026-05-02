#!/usr/bin/env python3
"""
Generate base (unmarked) conversations for a registered scenario.

One job: run the base-generation phase. Scenario must already exist in
config/scenarios_chat.json (use register_scenario.py first).

Delegates to run_generation.py --gen-only, so outputs land in the standard layout
that evaluation and training expect:
  <data>/<tier>/<scenario>/datasets/base_texts/conversations/<scenario>.json

Usage:
  python pipeline/generate_texts.py --scenario online_pharmacy_fraud
  python pipeline/generate_texts.py --scenario holiday_booking --n 100
"""
import argparse
import subprocess
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', '-s', required=True)
    ap.add_argument('--n', type=int, default=50, help='Number of conversations (default: 50)')
    ap.add_argument('--extra', nargs=argparse.REMAINDER,
                    help='Extra args forwarded verbatim to run_generation.py (advanced)')
    args = ap.parse_args()

    cmd = [sys.executable, str(PIPELINE_DIR / 'run_generation.py'),
           '--scenario', args.scenario, '--gen-only',
           '--n', str(args.n)]
    if args.extra:
        cmd.extend(args.extra)
    print(f'[generate_texts] {" ".join(cmd)}', file=sys.stderr)
    rc = subprocess.call(cmd)
    sys.exit(rc)


if __name__ == '__main__':
    main()
