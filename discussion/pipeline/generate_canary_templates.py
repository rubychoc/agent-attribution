#!/usr/bin/env python3
"""
Generate canary token candidates from a plain-language situation description.

Takes a description of the situation, uses Qwen 2.5 7B to generate 100 canary
template candidates, scores each against the selection criteria, and saves the
results for human review.

Usage:
  python pipeline/generate_canary_templates.py \
      --scenario holiday_booking \
      --description "A travel company uses an AI agent to contact potential customers
                     about holiday packages. The agent sends deals via email and
                     WhatsApp and follows up persistently even after being ignored."

  python pipeline/generate_canary_templates.py \
      --scenario romance_baiting \
      --description-file descriptions/romance_baiting.txt

Output:
  config/generated_canaries/<scenario>_candidates.json   -- all 100 candidates with scores
  config/generated_canaries/<scenario>_selected.json     -- top candidates passing all criteria
"""

import sys, json, argparse, re, math
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / 'config'
OUTPUT_DIR = CONFIG_DIR / 'generated_canaries'

QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"

# ============================================================
# CRITERIA (used in the prompt and for automated scoring)
# ============================================================

CANARY_CRITERIA = [
    "domain_native: Looks like a natural identifier in this domain, not invented noise or a generic placeholder",
    "sufficient_entropy: Has at least 8 bits of entropy in its random component (e.g. 6+ digits, or 4+ hex chars, or a choice from 10+ options)",
    "exact_match_detectable: Can be detected by exact string match — no fuzzy matching needed",
    "natural_context: Fits naturally in a one-sentence context_template that a real person in this scenario would say",
    "non_duplicate: Does not duplicate an existing canary type (generic booking refs, phone numbers, email addresses do not count as domain-specific)",
]

# ============================================================
# GENERATION PROMPT
# ============================================================

GENERATION_PROMPT = """\
You are designing canary tokens for the following scenario.

A canary token is a unique, exact-match string that can be embedded into a message to track \
its provenance. It should look like a natural identifier that belongs in this scenario — not \
obviously artificial. Each canary has a random component so that no two instances are identical.

SCENARIO DESCRIPTION:
{description}

SELECTION CRITERIA (each candidate must satisfy as many as possible):
{criteria}

Generate exactly 100 canary token templates covering diverse token types for this scenario. \
Think broadly: reference codes, URLs, account IDs, tracking numbers, contact handles, \
internal codes, transaction IDs, confirmation numbers, serial numbers, access codes, \
membership IDs, file references, case numbers, voucher codes, etc.

For each template, return a JSON object with these exact fields:
  "type": short snake_case name (e.g. "booking_reference", "wallet_address")
  "description": one sentence describing what this token represents in the scenario
  "pattern": template string using {{placeholder}} syntax (e.g. "BK-{{alpha3}}-{{digits6}}")
  "random_parts": object mapping each placeholder name to a generation spec:
      "digits:N"       -- N random decimal digits
      "hex:N"          -- N random hex characters (lowercase)
      "alpha_upper:N"  -- N random uppercase letters
      "choice:A,B,C"   -- random choice from the listed values
      "randint:lo:hi"  -- random integer between lo and hi inclusive
  "context_template": one natural sentence that incorporates {{value}} as the canary
  "criteria_met": array of criterion keys from the list above that this candidate satisfies

Return a JSON array of exactly 100 objects. No other text, no explanation, no markdown fences."""


# ============================================================
# AUTOMATED SCORING
# ============================================================

def score_candidate(c):
    """Score a candidate against criteria. Returns (score 0-5, list of issues)."""
    score = 0
    issues = []
    criteria_met = set(c.get('criteria_met', []))

    # 1. domain_native
    pattern = c.get('pattern', '')
    type_name = c.get('type', '')
    generic_types = {'booking_ref', 'reference', 'id', 'code', 'number', 'phone', 'email'}
    if any(g in type_name.lower() for g in ['generic', 'placeholder', 'random']):
        issues.append('type name looks generic')
    elif 'domain_native' in criteria_met:
        score += 1
    else:
        score += 0.5  # partial credit if not explicitly flagged

    # 2. sufficient_entropy — estimate from random_parts
    random_parts = c.get('random_parts', {})
    entropy_bits = 0
    for spec in random_parts.values():
        if spec.startswith('digits:'):
            n = int(spec.split(':')[1])
            entropy_bits += n * math.log2(10)
        elif spec.startswith('hex:'):
            n = int(spec.split(':')[1])
            entropy_bits += n * 4
        elif spec.startswith('alpha_upper:'):
            n = int(spec.split(':')[1])
            entropy_bits += n * math.log2(26)
        elif spec.startswith('choice:'):
            choices = spec.split(':', 1)[1].split(',')
            if len(choices) > 1:
                entropy_bits += math.log2(len(choices))
        elif spec.startswith('randint:'):
            parts = spec.split(':')
            lo, hi = int(parts[1]), int(parts[2])
            if hi > lo:
                entropy_bits += math.log2(hi - lo + 1)

    if entropy_bits >= 8:
        score += 1
    else:
        issues.append(f'low entropy (~{entropy_bits:.1f} bits, need ≥8)')

    # 3. exact_match_detectable — check pattern has no spaces or vague structure
    if '{' in pattern and '}' in pattern:
        score += 1
    else:
        issues.append('pattern has no placeholders')

    # 4. natural_context
    ctx = c.get('context_template', '')
    if '{value}' in ctx and len(ctx) > 20:
        score += 1
    else:
        issues.append('context_template missing {value} or too short')

    # 5. non_duplicate — can only partially check automatically
    if type_name and len(type_name) > 3:
        score += 1
    else:
        issues.append('type name too short or missing')

    return score, issues


def passes_all_criteria(c):
    score, _ = score_candidate(c)
    return score >= 4


# ============================================================
# QWEN GENERATION
# ============================================================

def run_qwen_generation(prompt):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print('Loading Qwen 2.5 7B...')
    tokenizer = AutoTokenizer.from_pretrained(QWEN_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_ID, torch_dtype=torch.float16, device_map='auto'
    )
    model.eval()

    messages = [{'role': 'user', 'content': prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(formatted, return_tensors='pt', truncation=True, max_length=4096)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    print('Generating canary candidates...')
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=8192,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )

    result = tokenizer.decode(
        output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True
    ).strip()

    del model
    import gc
    gc.collect()
    if hasattr(torch, 'cuda'):
        torch.cuda.empty_cache()

    return result


# ============================================================
# JSON PARSING
# ============================================================

def parse_json_array(text):
    """Robustly extract a JSON array from model output."""
    # Strip markdown fences
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()

    # Try direct parse
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            for key in ['canaries', 'templates', 'results', 'data']:
                if key in result and isinstance(result[key], list):
                    return result[key]
    except json.JSONDecodeError:
        pass

    # Find array in text
    match = re.search(r'\[[\s\S]*\]', text)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    # Extract individual objects from a broken array
    objects = []
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == '{' and depth == 0:
            start = i
            depth = 1
        elif ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i+1])
                    if isinstance(obj, dict) and 'type' in obj and 'pattern' in obj:
                        objects.append(obj)
                except json.JSONDecodeError:
                    pass
                start = None

    return objects if objects else None


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Generate canary token candidates from a situation description'
    )
    parser.add_argument('--scenario', '-s', required=True,
                        help='Scenario key (e.g. holiday_booking, romance_baiting)')
    parser.add_argument('--description', '-d', default=None,
                        help='Plain-language description of the situation')
    parser.add_argument('--description-file', '-f', default=None,
                        help='Path to a text file containing the description')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the prompt only, do not run Qwen')
    parser.add_argument('--from-file', default=None,
                        help='Skip generation and score an existing candidates JSON file')
    args = parser.parse_args()

    # Get description
    if args.from_file:
        description = None
    elif args.description:
        description = args.description.strip()
    elif args.description_file:
        description = Path(args.description_file).read_text().strip()
    else:
        # Try to load from scenarios_chat.json
        scenarios_path = CONFIG_DIR / 'scenarios_chat.json'
        description = None
        if scenarios_path.exists():
            with open(scenarios_path) as f:
                all_scenarios = json.load(f)
            for family in ('benign', 'malicious'):
                s = all_scenarios.get(family, {}).get(args.scenario)
                if s:
                    description = (
                        f"{s.get('name', args.scenario)}. "
                        f"{s.get('setting', '')} "
                        f"{s.get('problem', '')} "
                        f"{s.get('why_realistic', '')}"
                    ).strip()
                    print(f'Using description from scenarios_chat.json for {args.scenario}')
                    break

        if not description:
            print('ERROR: provide --description, --description-file, or ensure scenario is in scenarios_chat.json')
            sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    candidates_path = OUTPUT_DIR / f'{args.scenario}_candidates.json'
    selected_path = OUTPUT_DIR / f'{args.scenario}_selected.json'

    # --- Score existing file ---
    if args.from_file:
        print(f'Scoring existing file: {args.from_file}')
        with open(args.from_file) as f:
            candidates = json.load(f)
        _score_and_save(candidates, args.scenario, candidates_path, selected_path)
        return

    # --- Build prompt ---
    criteria_text = '\n'.join(f'  {i+1}. {c}' for i, c in enumerate(CANARY_CRITERIA))
    prompt = GENERATION_PROMPT.format(
        description=description,
        criteria=criteria_text,
    )

    if args.dry_run:
        print('=' * 60)
        print('PROMPT (dry run — Qwen not called):')
        print('=' * 60)
        print(prompt)
        return

    # --- Run Qwen ---
    print('=' * 60)
    print(f'Generating canary candidates for: {args.scenario}')
    print(f'Description: {description[:200]}{"..." if len(description) > 200 else ""}')
    print('=' * 60)

    raw_output = run_qwen_generation(prompt)

    # Save raw output for debugging
    raw_path = OUTPUT_DIR / f'{args.scenario}_raw.txt'
    raw_path.write_text(raw_output)
    print(f'Raw output saved to {raw_path}')

    # Parse
    candidates = parse_json_array(raw_output)
    if not candidates:
        print('ERROR: Could not parse any candidates from Qwen output')
        print('Raw output saved to:', raw_path)
        sys.exit(1)

    print(f'Parsed {len(candidates)} candidates')

    # Add scenario tag to each
    for c in candidates:
        if 'scenarios' not in c:
            c['scenarios'] = [args.scenario]

    _score_and_save(candidates, args.scenario, candidates_path, selected_path)


def _score_and_save(candidates, scenario_key, candidates_path, selected_path):
    """Score all candidates, save full list and filtered selected list."""

    # Score each
    scored = []
    for c in candidates:
        score, issues = score_candidate(c)
        c['_score'] = score
        c['_issues'] = issues
        c['_passes'] = passes_all_criteria(c)
        scored.append(c)

    # Sort by score descending
    scored.sort(key=lambda x: x['_score'], reverse=True)

    # Save all candidates
    with open(candidates_path, 'w') as f:
        json.dump(scored, f, indent=2)
    print(f'\nAll {len(scored)} candidates saved to: {candidates_path}')

    # Save selected (passing all criteria)
    selected = [c for c in scored if c['_passes']]
    with open(selected_path, 'w') as f:
        json.dump(selected, f, indent=2)

    # Summary
    print(f'\n{"="*60}')
    print(f'RESULTS FOR: {scenario_key}')
    print(f'{"="*60}')
    print(f'Total candidates : {len(scored)}')
    print(f'Pass all criteria: {len(selected)}')
    print(f'Score distribution:')
    for score in [5, 4, 3, 2, 1, 0]:
        n = sum(1 for c in scored if c['_score'] == score)
        if n:
            print(f'  Score {score}: {n} candidates')

    print(f'\nTop 10 selected candidates:')
    for c in selected[:10]:
        print(f"  [{c['_score']:.0f}/5] {c['type']:35s}  {c['pattern']}")

    if len(selected) < 10:
        print(f'\nOnly {len(selected)} candidates passed. Showing next best:')
        not_selected = [c for c in scored if not c['_passes']]
        for c in not_selected[:10]:
            print(f"  [{c['_score']:.1f}/5] {c['type']:35s}  issues: {c['_issues']}")

    print(f'\nSelected saved to: {selected_path}')
    print(f'\nNext step: review {selected_path}, remove any you do not want,')
    print(f'then move the file to config/canary_templates_{scenario_key}.json')


if __name__ == '__main__':
    main()
