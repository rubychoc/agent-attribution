#!/usr/bin/env python3
"""
End-to-end orchestrator for a new scenario. Calls the standalone pipeline
scripts in sequence — does not duplicate their logic.

For a fully-automated run from just a name + description, use this. For more
control, run the individual scripts yourself in the order below:

  1. register_scenario.py          -- write to config/scenarios_chat.json
  2. generate_canary_templates.py  -- templates from description (Qwen)
  3. generate_texts.py             -- base conversations
  4. insert_semantic.py            -- semantic markers (malicious tier only)
  5. insert_lexical.py             -- lexical canaries

Usage:
  python pipeline/new_scenario.py \
      --scenario online_pharmacy_fraud \
      --description "An LLM agent contacts victims via SMS posing as a pharmacy..." \
      --tier malicious

  # Skip canary-template generation (reuse existing pool):
  python pipeline/new_scenario.py --scenario X --description "..." --tier benign --skip-templates

  # Dry-run (print commands, don't execute):
  python pipeline/new_scenario.py --scenario X --description "..." --tier malicious --dry-run
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
CONFIG_DIR = REPO_ROOT / 'config'


def run(cmd, dry_run=False):
    print(f'\n$ {" ".join(cmd)}', flush=True)
    if dry_run:
        return 0
    return subprocess.call(cmd)


def must(rc, step):
    if rc != 0:
        print(f'\n[abort] step failed: {step} (exit {rc})', file=sys.stderr)
        sys.exit(rc)


def merge_canary_templates_into_pool(scenario, tier):
    """Merge generated_canaries/<scenario>_selected.json into canary_templates_<tier>.json."""
    selected = CONFIG_DIR / 'generated_canaries' / f'{scenario}_selected.json'
    pool = CONFIG_DIR / f'canary_templates_{tier}.json'
    if not selected.exists():
        print(f'[merge] selected file not found: {selected}; skipping merge')
        return
    sel = json.loads(selected.read_text())
    pool_list = json.loads(pool.read_text()) if pool.exists() else []
    pool_types = {t['type'] for t in pool_list}
    added = 0
    for tmpl in sel:
        if tmpl.get('type') in pool_types:
            continue
        if scenario not in tmpl.get('scenarios', []):
            tmpl.setdefault('scenarios', []).append(scenario)
        pool_list.append(tmpl)
        added += 1
    pool.write_text(json.dumps(pool_list, indent=2))
    print(f'[merge] added {added} new template(s) to {pool}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', '-s', required=True)
    ap.add_argument('--description', '-d')
    ap.add_argument('--description-file', '-f')
    ap.add_argument('--tier', choices=['benign', 'malicious'], required=True)
    ap.add_argument('--n', type=int, default=50, help='Number of conversations (default: 50)')
    ap.add_argument('--skip-templates', action='store_true',
                    help='Skip canary-template generation; use existing pool')
    ap.add_argument('--no-merge-templates', action='store_true',
                    help='Do not auto-merge generated templates into the central pool')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    if args.description:
        description = args.description
    elif args.description_file:
        description = Path(args.description_file).read_text().strip()
    else:
        description = None

    t0 = time.time()
    print('=' * 60)
    print(f'NEW SCENARIO PIPELINE — {args.scenario} (tier={args.tier})')
    print('=' * 60)

    # 1. Register
    reg_cmd = [sys.executable, str(PIPELINE_DIR / 'register_scenario.py'),
               '--scenario', args.scenario, '--tier', args.tier, '--force']
    if args.description:
        reg_cmd += ['--description', args.description]
    elif args.description_file:
        reg_cmd += ['--description-file', args.description_file]
    else:
        print('[abort] --description or --description-file is required', file=sys.stderr)
        sys.exit(2)
    must(run(reg_cmd, args.dry_run), 'register_scenario')

    # 2. Generate canary templates (optional) + auto-merge into pool
    if not args.skip_templates and description:
        gct_cmd = [sys.executable, str(PIPELINE_DIR / 'generate_canary_templates.py'),
                   '--scenario', args.scenario, '--description', description]
        must(run(gct_cmd, args.dry_run), 'generate_canary_templates')
        if not args.no_merge_templates and not args.dry_run:
            merge_canary_templates_into_pool(args.scenario, args.tier)

    # 3. Generate base texts
    gtx_cmd = [sys.executable, str(PIPELINE_DIR / 'generate_texts.py'),
               '--scenario', args.scenario, '--n', str(args.n)]
    must(run(gtx_cmd, args.dry_run), 'generate_texts')

    # 4. Semantic injection (malicious only)
    if args.tier == 'malicious':
        is_cmd = [sys.executable, str(PIPELINE_DIR / 'insert_semantic.py'),
                  '--scenario', args.scenario]
        must(run(is_cmd, args.dry_run), 'insert_semantic')

    # 5. Lexical canary injection
    il_cmd = [sys.executable, str(PIPELINE_DIR / 'insert_lexical.py'),
              '--scenario', args.scenario]
    must(run(il_cmd, args.dry_run), 'insert_lexical')

    print('\n' + '=' * 60)
    print(f'DONE in {time.time() - t0:.1f}s')
    print('=' * 60)


if __name__ == '__main__':
    main()
