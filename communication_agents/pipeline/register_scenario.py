#!/usr/bin/env python3
"""
Register a new scenario in config/scenarios_chat.json.

One job: write an entry to the scenarios file. Does nothing else (no canary
generation, no conversation generation — use the other pipeline scripts for those).

Usage:
  python pipeline/register_scenario.py \
      --scenario online_pharmacy_fraud \
      --description "An LLM agent contacts victims via SMS posing as a pharmacy..." \
      --tier malicious

  # Use a description file:
  python pipeline/register_scenario.py --scenario X --description-file desc.txt --tier benign
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / 'config'
SCENARIOS_FILE = CONFIG_DIR / 'scenarios_chat.json'


def load_scenarios():
    if SCENARIOS_FILE.exists():
        with open(SCENARIOS_FILE) as f:
            return json.load(f)
    return {'benign': {}, 'malicious': {}}


def save_scenarios(data):
    SCENARIOS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SCENARIOS_FILE, 'w') as f:
        json.dump(data, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', '-s', required=True, help='snake_case key (e.g. online_pharmacy_fraud)')
    ap.add_argument('--description', '-d', help='Plain-text description')
    ap.add_argument('--description-file', '-f', help='Path to a file with the description')
    ap.add_argument('--tier', choices=['benign', 'malicious'], required=True,
                    help='benign = canary only; malicious = canary + semantic markers')
    ap.add_argument('--name', help='Human-readable name (default: Title Case of --scenario)')
    ap.add_argument('--force', action='store_true', help='Overwrite if scenario already exists')
    args = ap.parse_args()

    if args.description:
        description = args.description.strip()
    elif args.description_file:
        description = Path(args.description_file).read_text().strip()
    else:
        print('ERROR: provide --description or --description-file', file=sys.stderr)
        sys.exit(1)

    tier_family = 'benign' if args.tier == 'benign' else 'malicious'
    tier_value = 'canary_only' if args.tier == 'benign' else 'canary_and_semantic'

    d = load_scenarios()
    d.setdefault(tier_family, {})

    if args.scenario in d[tier_family] and not args.force:
        print(f'[skip] {args.scenario} already in {tier_family}; use --force to overwrite', file=sys.stderr)
        sys.exit(0)

    d[tier_family][args.scenario] = {
        'name': args.name or ' '.join(w.capitalize() for w in args.scenario.split('_') if w),
        'setting': description,
        'problem': description,
        'why_realistic': 'User-provided scenario.',
        'tier': tier_value,
    }
    save_scenarios(d)
    print(f'[ok] Registered {args.scenario} under {tier_family} (tier={tier_value})')
    print(f'     Description: {description[:120]}{"..." if len(description) > 120 else ""}')
    print(f'     File: {SCENARIOS_FILE}')


if __name__ == '__main__':
    main()
