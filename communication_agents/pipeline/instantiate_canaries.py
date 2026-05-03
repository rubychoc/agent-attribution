#!/usr/bin/env python3
"""
Instantiate canary templates → concrete canary values (ground truth).

One job: take canary templates + a count → produce N concrete canary instances.
Does NOT insert them into any text (use insert_lexical.py for that).

Templates come from config/canary_templates_<tier>.json, optionally filtered by
scenario. Each instance has: type, value (the exact-match string), context (a
natural sentence), and uid.

Usage:
  # From the existing pool, picking templates assigned to a scenario:
  python pipeline/instantiate_canaries.py \
      --tier malicious --scenario tech_support_scam --n 5 --out canaries.json

  # From an explicit template file (e.g. one you generated with generate_canary_templates.py):
  python pipeline/instantiate_canaries.py \
      --templates-file config/generated_canaries/my_scenario_selected.json \
      --n 10 --out canaries.json

  # Print to stdout without writing:
  python pipeline/instantiate_canaries.py --tier benign --scenario holiday_booking --n 3

Output shape: JSON list of
  [{"uid": "...", "type": "...", "value": "...", "context": "..."}]
"""
import argparse
import json
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
CONFIG_DIR = REPO_ROOT / 'config'

sys.path.insert(0, str(PIPELINE_DIR))
from canary_utils import generate_canary_instance  # noqa: E402


def load_templates(tier=None, scenario=None, templates_file=None):
    if templates_file:
        data = json.loads(Path(templates_file).read_text())
        # Accept either a list of templates or the generate_canary_templates.py output
        # shape ({candidates: [...], selected: [...]}).
        if isinstance(data, dict) and 'selected' in data:
            return data['selected']
        if isinstance(data, list):
            return data
        raise ValueError(f'{templates_file}: unsupported shape')

    if tier is None:
        raise SystemExit('Provide either --templates-file or --tier')
    path = CONFIG_DIR / f'canary_templates_{tier}.json'
    if not path.exists():
        raise SystemExit(f'Template pool not found: {path}')
    templates = json.loads(path.read_text())
    if scenario:
        templates = [t for t in templates if scenario in (t.get('scenarios') or [])]
        if not templates:
            raise SystemExit(f'No templates for scenario={scenario} in {path}')
    return templates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tier', choices=['benign', 'malicious'],
                    help='Pick from the shared pool for this tier.')
    ap.add_argument('--scenario', help='Filter templates assigned to this scenario.')
    ap.add_argument('--templates-file',
                    help='Use templates from this file instead of the shared pool.')
    ap.add_argument('--n', type=int, default=3, help='Number of canary instances to generate.')
    ap.add_argument('--unique-types', action='store_true',
                    help='Ensure no two instances share the same template type.')
    ap.add_argument('--out', help='Output JSON path (default stdout).')
    args = ap.parse_args()

    templates = load_templates(tier=args.tier, scenario=args.scenario, templates_file=args.templates_file)
    print(f'[instantiate] loaded {len(templates)} templates', file=sys.stderr)

    import random
    if args.unique_types and len(templates) < args.n:
        print(f'[warn] only {len(templates)} unique types available; capping --n', file=sys.stderr)
        args.n = len(templates)

    if args.unique_types:
        chosen = random.sample(templates, args.n)
    else:
        chosen = [random.choice(templates) for _ in range(args.n)]

    instances = [generate_canary_instance(t) for t in chosen]
    blob = json.dumps(instances, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(blob)
        print(f'[ok] wrote {len(instances)} instances to {args.out}', file=sys.stderr)
    else:
        print(blob)


if __name__ == '__main__':
    main()
