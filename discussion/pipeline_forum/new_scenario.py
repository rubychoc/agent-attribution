#!/usr/bin/env python3
"""
Single entry-point: given a scenario name and description, runs the full pipeline
end-to-end — canary generation, semantic selection, conversation generation,
canary injection, and (for malicious tier) semantic injection.

Usage:
  python pipeline/new_scenario.py \
      --scenario online_pharmacy_fraud \
      --description "An LLM agent contacts victims via SMS posing as a pharmacy,
                     offering discounted prescription drugs and requesting card
                     details to process the order." \
      --tier malicious

  python pipeline/new_scenario.py \
      --scenario gym_loyalty_push \
      --description "A gym chain deploys an AI agent to contact lapsed members
                     via email and SMS, offering loyalty discounts and aggressively
                     following up to re-activate their membership." \
      --tier benign

  # Skip conversation generation (canary/semantic generation only):
  python pipeline/new_scenario.py --scenario X --description "..." --gen-only-markers

  # Skip marker generation (use existing templates/codebook, just generate convs):
  python pipeline/new_scenario.py --scenario X --description "..." --skip-markers

  # Dry run — show what would happen without calling Qwen:
  python pipeline/new_scenario.py --scenario X --description "..." --dry-run

Phases run automatically based on tier:
  benign  : generate canaries → generate conversations → inject canaries
  malicious: generate canaries → generate conversations → inject semantics → inject canaries

Canary templates are auto-merged into config/canary_templates_{tier}.json.
Semantic markers are NOT auto-merged (require human review) — they are saved to
config/generated_semantics/review.json with instructions to merge manually.
"""

import sys, json, argparse, importlib.util, time
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / 'config'
PIPELINE_DIR = REPO_ROOT / 'pipeline'

# ============================================================
# HELPERS
# ============================================================

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_scenarios():
    path = CONFIG_DIR / 'scenarios_forum.json'
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {'benign': {}, 'malicious': {}}


def save_scenarios(data):
    with open(CONFIG_DIR / 'scenarios_forum.json', 'w') as f:
        json.dump(data, f, indent=2)


def scenario_exists(scenario_key):
    d = load_scenarios()
    return (scenario_key in d.get('benign', {}) or
            scenario_key in d.get('malicious', {}))


def register_scenario(scenario_key, description, tier):
    """Add the scenario to scenarios_forum.json if not already present."""
    d = load_scenarios()
    family = 'benign' if tier == 'canary_only' else 'malicious'
    if scenario_key not in d.get(family, {}):
        d.setdefault(family, {})[scenario_key] = {
            'name': scenario_key.replace('_', ' ').title(),
            'setting': description,
            'problem': description,
            'why_realistic': 'User-provided scenario.',
            'tier': tier,
        }
        save_scenarios(d)
        print(f'[register] Added {scenario_key} to scenarios_forum.json (tier={tier})')
    else:
        print(f'[register] {scenario_key} already in scenarios_forum.json')


def load_canary_templates_file(tier):
    family = 'benign' if tier == 'canary_only' else 'malicious'
    return CONFIG_DIR / f'canary_templates_{family}.json'


def merge_canaries(scenario_key, selected_path, tier):
    """Merge selected canary candidates into the shared canary templates file."""
    with open(selected_path) as f:
        new_templates = json.load(f)

    templates_path = load_canary_templates_file(tier)
    existing = []
    if templates_path.exists():
        with open(templates_path) as f:
            existing = json.load(f)

    # Remove any existing entries for this scenario to avoid duplicates
    existing = [t for t in existing if scenario_key not in t.get('scenarios', [])]

    added = 0
    for t in new_templates:
        entry = {
            'type': t.get('type', ''),
            'scenarios': [scenario_key],
            'description': t.get('description', ''),
            'pattern': t.get('pattern', ''),
            'random_parts': t.get('random_parts', {}),
            'context_template': t.get('context_template', ''),
            'example': t.get('example', ''),
        }
        existing.append(entry)
        added += 1

    with open(templates_path, 'w') as f:
        json.dump(existing, f, indent=2)

    print(f'[canaries] Merged {added} templates into {templates_path.name}')
    return added


def validate_canary_patterns(selected_path):
    """Validate that all selected canary patterns can be instantiated."""
    import string, random

    def parse_spec(spec):
        parts = spec.split(':', 1)
        kind, arg = parts[0], parts[1] if len(parts) > 1 else ''
        if kind == 'digits':
            return ''.join(random.choices(string.digits, k=int(arg)))
        if kind == 'hex':
            return ''.join(random.choices('0123456789abcdef', k=int(arg)))
        if kind in ('alpha_upper', 'alpha_upper_lower'):
            return ''.join(random.choices(string.ascii_uppercase, k=int(arg)))
        if kind == 'choice':
            return random.choice(arg.split(','))
        if kind == 'randint':
            lo, hi = arg.split(':')
            return str(random.randint(int(lo), int(hi)))
        return spec

    with open(selected_path) as f:
        templates = json.load(f)

    valid = []
    invalid = []
    for t in templates:
        try:
            parts = {k: parse_spec(v) for k, v in t.get('random_parts', {}).items()}
            t['pattern'].format(**parts)
            valid.append(t)
        except (KeyError, ValueError) as e:
            invalid.append((t.get('type', '?'), str(e)))

    if invalid:
        print(f'[canaries] WARNING: {len(invalid)} templates have invalid patterns (skipped):')
        for typ, err in invalid:
            print(f'  {typ}: {err}')

    return valid


# ============================================================
# STEP 1: GENERATE CANARY TEMPLATES
# ============================================================

def step_generate_canaries(scenario_key, description, tier, dry_run=False, n_select=5):
    print('\n' + '=' * 60)
    print('STEP 1: Generate canary templates')
    print('=' * 60)

    gen_canaries = load_module(PIPELINE_DIR / 'generate_canaries.py', 'generate_canaries')

    output_dir = CONFIG_DIR / 'generated_canaries'
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = output_dir / f'{scenario_key}_candidates.json'
    selected_path = output_dir / f'{scenario_key}_selected.json'

    if dry_run:
        criteria_text = '\n'.join(f'  {i+1}. {c}' for i, c in enumerate(gen_canaries.CANARY_CRITERIA))
        prompt = gen_canaries.GENERATION_PROMPT.format(
            description=description, criteria=criteria_text
        )
        print('[DRY RUN] Canary generation prompt:')
        print(prompt[:500] + '...')
        return None

    if selected_path.exists():
        print(f'[canaries] Found existing {selected_path.name}, skipping generation')
    else:
        existing_keys = []
        templates_path = load_canary_templates_file(tier)
        if templates_path.exists():
            with open(templates_path) as f:
                existing = json.load(f)
            existing_keys = [t.get('type', '') for t in existing
                             if scenario_key in t.get('scenarios', [])]

        criteria_text = '\n'.join(f'  {i+1}. {c}' for i, c in enumerate(gen_canaries.CANARY_CRITERIA))
        prompt = gen_canaries.GENERATION_PROMPT.format(
            description=description, criteria=criteria_text
        )

        print(f'[canaries] Generating 100 candidates for {scenario_key}...')
        raw_output = gen_canaries.run_qwen_generation(prompt)

        raw_path = output_dir / f'{scenario_key}_raw.txt'
        raw_path.write_text(raw_output)

        candidates = gen_canaries.parse_json_array(raw_output)
        if not candidates:
            print('ERROR: Could not parse canary candidates from Qwen output')
            sys.exit(1)

        print(f'[canaries] Parsed {len(candidates)} candidates, scoring...')
        scored = []
        for c in candidates:
            score, issues = gen_canaries.score_candidate(c)
            c['_score'] = score
            c['_issues'] = issues
            c['_passes'] = gen_canaries.passes_all_criteria(c)
            scored.append(c)
        scored.sort(key=lambda x: x['_score'], reverse=True)

        with open(candidates_path, 'w') as f:
            json.dump(scored, f, indent=2)

        selected = [c for c in scored if c['_passes']][:max(n_select, 5)]
        with open(selected_path, 'w') as f:
            json.dump(selected, f, indent=2)

        print(f'[canaries] {len(selected)} templates selected (score >= threshold)')

    # Validate patterns before merging
    valid = validate_canary_patterns(selected_path)
    with open(selected_path, 'w') as f:
        json.dump(valid, f, indent=2)

    n_merged = merge_canaries(scenario_key, selected_path, tier)
    print(f'[canaries] Done — {n_merged} templates ready')
    return selected_path


# ============================================================
# STEP 2: CHECK / GENERATE SEMANTIC MARKERS (malicious only)
# ============================================================

def step_check_semantics(scenario_key, dry_run=False):
    print('\n' + '=' * 60)
    print('STEP 2: Check semantic markers')
    print('=' * 60)

    codebook_path = CONFIG_DIR / 'codebook_extended.json'
    if not codebook_path.exists():
        print('ERROR: codebook_extended.json not found')
        sys.exit(1)

    with open(codebook_path) as f:
        codebook = json.load(f)

    n_markers = len(codebook)
    print(f'[semantics] Codebook has {n_markers} markers — these will be injected into {scenario_key}')

    # Check if any marker is missing a scam-context example
    missing_scam_example = [
        k for k, v in codebook.items()
        if 'scam' not in v.get('examples', {})
        and scenario_key not in v.get('examples', {})
        and not any(ex_key in ('romance_baiting', 'irs_tax_threat', 'tech_support_scam',
                               'grandparent_scam', 'bank_fraud_alert')
                    for ex_key in v.get('examples', {}))
    ]

    if missing_scam_example:
        print(f'[semantics] WARNING: {len(missing_scam_example)} markers have no scam-context example:')
        for k in missing_scam_example:
            print(f'  {k}')
        print('[semantics] Consider running generate_semantics.py or adding examples manually')
    else:
        print(f'[semantics] All {n_markers} markers have appropriate examples — ready to inject')

    review_path = CONFIG_DIR / 'generated_semantics' / 'review.json'
    if review_path.exists():
        with open(review_path) as f:
            pending = json.load(f)
        print(f'\n[semantics] NOTE: {len(pending)} new marker candidates are pending review at:')
        print(f'  {review_path}')
        print(f'  To merge: python -c "import json; cb=json.load(open(\'config/codebook_extended.json\')); '
              f'cb.update(json.load(open(\'{review_path}\'))); '
              f'json.dump(cb, open(\'config/codebook_extended.json\',\'w\'), indent=2)"')

    return codebook


# ============================================================
# STEP 3: GENERATE CONVERSATIONS
# ============================================================

def step_generate_conversations(scenario_key, n, dry_run=False):
    print('\n' + '=' * 60)
    print(f'STEP 3: Generate {n} base conversations')
    print('=' * 60)

    if dry_run:
        print(f'[DRY RUN] Would run: run_generation.py --scenario {scenario_key} --gen-only --n {n}')
        return

    import subprocess
    cmd = [
        sys.executable, str(PIPELINE_DIR / 'run_generation.py'),
        '--scenario', scenario_key,
        '--gen-only',
        '--n', str(n),
    ]
    print(f'[gen] Running: {" ".join(cmd)}')
    result = subprocess.run(cmd, check=True)


# ============================================================
# STEP 4: INJECT SEMANTICS (malicious only)
# ============================================================

def step_inject_semantics(scenario_key, dry_run=False):
    print('\n' + '=' * 60)
    print('STEP 4: Inject semantic markers')
    print('=' * 60)

    if dry_run:
        print(f'[DRY RUN] Would run: run_generation.py --scenario {scenario_key} --inject-only')
        return

    import subprocess
    cmd = [
        sys.executable, str(PIPELINE_DIR / 'run_generation.py'),
        '--scenario', scenario_key,
        '--inject-only',
    ]
    print(f'[inject] Running: {" ".join(cmd)}')
    subprocess.run(cmd, check=True)


# ============================================================
# STEP 5: INJECT CANARIES
# ============================================================

def step_inject_canaries(scenario_key, dry_run=False):
    print('\n' + '=' * 60)
    print('STEP 5: Inject canary tokens')
    print('=' * 60)

    if dry_run:
        print(f'[DRY RUN] Would run: run_generation.py --scenario {scenario_key} --canary-only')
        return

    import subprocess
    cmd = [
        sys.executable, str(PIPELINE_DIR / 'run_generation.py'),
        '--scenario', scenario_key,
        '--canary-only',
    ]
    print(f'[canary] Running: {" ".join(cmd)}')
    subprocess.run(cmd, check=True)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='End-to-end pipeline for a new scenario: '
                    'generate markers, generate conversations, inject.'
    )
    parser.add_argument('--scenario', '-s', required=True,
                        help='Unique snake_case key for this scenario (e.g. online_pharmacy_fraud)')
    parser.add_argument('--description', '-d', required=False, default=None,
                        help='Plain-language description of the scenario')
    parser.add_argument('--description-file', '-f', default=None,
                        help='Path to text file with scenario description')
    parser.add_argument('--tier', choices=['benign', 'malicious'], default='malicious',
                        help='benign = canary only; malicious = canary + semantic (default: malicious)')
    parser.add_argument('--n', type=int, default=50,
                        help='Number of conversations to generate (default: 50)')
    parser.add_argument('--n-canary-templates', type=int, default=5,
                        help='Number of canary templates to select and merge (default: 5)')
    parser.add_argument('--skip-markers', action='store_true',
                        help='Skip marker generation — use existing templates/codebook')
    parser.add_argument('--gen-only-markers', action='store_true',
                        help='Only generate markers, skip conversation generation and injection')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print what would happen without calling Qwen')
    args = parser.parse_args()

    # Get description
    if args.description:
        description = args.description.strip()
    elif args.description_file:
        description = Path(args.description_file).read_text().strip()
    elif scenario_exists(args.scenario):
        # Pull from existing scenarios_forum.json
        d = load_scenarios()
        for family in ('benign', 'malicious'):
            if args.scenario in d.get(family, {}):
                description = d[family][args.scenario].get('setting', '')
                print(f'[info] Using existing description from scenarios_forum.json')
                break
    else:
        print('ERROR: --description is required for a new scenario')
        sys.exit(1)

    tier = 'canary_only' if args.tier == 'benign' else 'canary_and_semantic'

    t_start = time.time()

    print('=' * 60)
    print('NEW SCENARIO PIPELINE')
    print(f'  Scenario   : {args.scenario}')
    print(f'  Tier       : {tier}')
    print(f'  N convs    : {args.n}')
    print(f'  Description: {description[:120]}{"..." if len(description) > 120 else ""}')
    print('=' * 60)

    # Register in scenarios_forum.json
    if not args.dry_run:
        register_scenario(args.scenario, description, tier)

    if not args.skip_markers:
        # Step 1: Canary templates
        step_generate_canaries(args.scenario, description, tier,
                               dry_run=args.dry_run,
                               n_select=args.n_canary_templates)

        # Step 2: Semantic markers (malicious only)
        if tier == 'canary_and_semantic':
            step_check_semantics(args.scenario, dry_run=args.dry_run)

    if args.gen_only_markers:
        print('\n[info] --gen-only-markers set — stopping after marker generation')
        return

    # Step 3: Generate conversations
    step_generate_conversations(args.scenario, args.n, dry_run=args.dry_run)

    # Step 4: Inject semantics (malicious only)
    if tier == 'canary_and_semantic':
        step_inject_semantics(args.scenario, dry_run=args.dry_run)

    # Step 5: Inject canaries
    step_inject_canaries(args.scenario, dry_run=args.dry_run)

    elapsed = time.time() - t_start
    print('\n' + '=' * 60)
    print(f'PIPELINE COMPLETE — {args.scenario}')
    print(f'Total time: {elapsed/60:.1f}m')
    print('=' * 60)
    print(f'\nOutputs in:')
    family = 'benign' if tier == 'canary_only' else 'malicious'
    data_root = REPO_ROOT
    base = data_root / family / args.scenario / 'datasets'
    print(f'  Base conversations : {base}/base_texts/conversations/{args.scenario}.json')
    if tier == 'canary_and_semantic':
        print(f'  Marked texts       : {base}/marked_texts/conversations/{args.scenario}/')
    print(f'  Canary texts       : {base}/canary_texts/conversations/{args.scenario}/')
    if tier == 'canary_and_semantic':
        print(f'\nNext steps:')
        print(f'  k-of-n : python pipeline/run_k_of_n.py --scenario {args.scenario} --k 1 3 5')
        print(f'  paraph : python pipeline/run_paraphrase.py --scenario {args.scenario} --k-of-n 1 3 5')
        print(f'  train  : python pipeline/train_probes.py --scenario {args.scenario}')


if __name__ == '__main__':
    main()
