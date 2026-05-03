"""
Canary token generation utilities (forum pipeline).

Generates unique, traceable canary tokens from 22 templates.
Each canary instance has a unique value (random digits/hex) so it can be
attributed to a specific conversation/thread via exact string match.

Canaries go into forum_user posts — the user watermarks their own text.
"""

import json
import random
import string
import uuid
from pathlib import Path

SCRIPT_BASE = Path(__file__).resolve().parent


# ============================================================
# Random part generators
# ============================================================

def _rand_digits(n):
    return ''.join(random.choices(string.digits, k=n))

def _rand_hex(n):
    return uuid.uuid4().hex[:n]

def _rand_alpha_upper(n):
    return ''.join(random.choices(string.ascii_uppercase, k=n))

def _generate_random_part(spec):
    """Parse a spec like 'digits:4' or 'choice:A,B,C' and return a random value."""
    if ':' not in spec:
        raise ValueError(f"Invalid random_part spec: {spec}")

    kind, arg = spec.split(':', 1)

    if kind == 'digits':
        return _rand_digits(int(arg))
    elif kind == 'hex':
        return _rand_hex(int(arg))
    elif kind == 'alpha_upper':
        return _rand_alpha_upper(int(arg))
    elif kind == 'alpha_lower':
        return ''.join(random.choices(string.ascii_lowercase, k=int(arg)))
    elif kind == 'alpha_upper_lower':
        return ''.join(random.choices(string.ascii_letters, k=int(arg)))
    elif kind == 'alphanum':
        return ''.join(random.choices(string.ascii_letters + string.digits, k=int(arg)))
    elif kind == 'alphanum_lower':
        return ''.join(random.choices(string.ascii_lowercase + string.digits, k=int(arg)))
    elif kind == 'choice':
        return random.choice(arg.split(','))
    elif kind == 'randint':
        lo, hi = arg.split(':')
        return str(random.randint(int(lo), int(hi)))
    else:
        raise ValueError(f"Unknown random_part kind: {kind}")


# ============================================================
# Template loading and instance generation
# ============================================================

def load_canary_templates(path=None):
    """Load canary templates from JSON file."""
    if path is None:
        path = SCRIPT_BASE / 'canary_templates.json'
    with open(path) as f:
        return json.load(f)


def generate_canary_value(template):
    """Generate a unique canary value from a template's pattern + random_parts."""
    parts = {}
    for key, spec in template['random_parts'].items():
        parts[key] = _generate_random_part(spec)
    return template['pattern'].format(**parts)


def generate_canary_instance(template):
    """
    Generate a unique canary instance from a template.

    Returns dict with:
      - type: template type name
      - value: the unique generated string (exact match target)
      - context: natural sentence incorporating the value
      - uid: globally unique ID for this instance
    """
    value = generate_canary_value(template)
    context = template['context_template'].format(value=value)
    return {
        'type': template['type'],
        'value': value,
        'context': context,
        'uid': uuid.uuid4().hex[:12],
    }


def select_canaries_for_conversation(templates, conv_id, n_min=1, n_max=3):
    """
    Select 1-3 random canary templates and generate unique instances.

    Args:
        templates: list of canary template dicts
        conv_id: conversation ID (stored in audit trail)
        n_min: minimum canaries per conversation
        n_max: maximum canaries per conversation

    Returns:
        list of canary instance dicts, each with conv_id added
    """
    n = random.randint(n_min, n_max)
    chosen = random.sample(templates, min(n, len(templates)))
    instances = []
    for tmpl in chosen:
        inst = generate_canary_instance(tmpl)
        inst['conv_id'] = conv_id
        instances.append(inst)
    return instances


# ============================================================
# Qwen injection prompt
# ============================================================

def make_canary_injection_prompt(user_message_text, canary_instance):
    """
    Create a Qwen prompt to rewrite a user message incorporating a canary token.

    The prompt explicitly requires the exact canary VALUE to survive verbatim —
    this is the key difference from semantic markers (which are stylistic/fuzzy).
    The surrounding text should flow naturally.
    """
    return (
        f"Rewrite the following faculty member message to naturally incorporate "
        f"the detail below. The rewrite MUST preserve the exact value shown "
        f"character-for-character — do not paraphrase, abbreviate, or alter the "
        f"value itself. The surrounding text should flow naturally as something "
        f"a professor would say.\n\n"
        f"DETAIL TO INCORPORATE: {canary_instance['context']}\n"
        f"EXACT VALUE THAT MUST APPEAR VERBATIM: {canary_instance['value']}\n\n"
        f"ORIGINAL MESSAGE:\n{user_message_text}\n\n"
        f"REWRITTEN MESSAGE (incorporate the detail naturally, keep the exact value intact):"
    )


# ============================================================
# Post-validation
# ============================================================

def validate_canary_in_text(text, canary_instance):
    """Check that the exact canary value appears in the rewritten text."""
    return canary_instance['value'] in text


# ============================================================
# CLI test
# ============================================================

if __name__ == '__main__':
    templates = load_canary_templates()
    print(f'Loaded {len(templates)} canary templates\n')

    # Generate 5 sample instances
    for i in range(5):
        tmpl = random.choice(templates)
        inst = generate_canary_instance(tmpl)
        print(f'  [{inst["type"]}] value={inst["value"]}')
        print(f'    context: {inst["context"]}')
        print(f'    uid: {inst["uid"]}\n')

    # Simulate a conversation selection
    print('--- Sample conversation canary selection ---')
    instances = select_canaries_for_conversation(templates, 'academic_outreach_42')
    for inst in instances:
        print(f'  [{inst["type"]}] {inst["value"]}')
