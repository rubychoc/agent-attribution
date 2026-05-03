#!/usr/bin/env python3
"""
Generate semantic marker candidates from a plain-language situation description.

Unlike canaries (which are scenario-specific), semantic markers are scenario-agnostic
stylistic writing patterns. This script is typically run ONCE to expand the shared
codebook, not once per scenario.

Uses Qwen 2.5 7B to generate 100 candidate markers, scores each against the selection
criteria, and saves results for human review alongside the existing codebook.

Usage:
  # Generate new candidates (adds to existing codebook)
  python pipeline/generate_semantic_markers.py

  # Generate with a custom focus description
  python pipeline/generate_semantic_markers.py \
      --description "Focus on patterns that appear in deceptive or manipulative
                     conversational text, especially those used to build false trust,
                     manufacture urgency, or extract compliance."

  # Dry run — print prompt only
  python pipeline/generate_semantic_markers.py --dry-run

  # Re-score an existing candidates file
  python pipeline/generate_semantic_markers.py --from-file config/generated_semantics/candidates.json

Output:
  config/generated_semantics/candidates.json   -- all 100 candidates with scores
  config/generated_semantics/selected.json     -- candidates passing all criteria
  config/generated_semantics/review.json       -- selected, deduplicated against existing codebook
"""

import sys, json, argparse, re
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / 'config'
OUTPUT_DIR = CONFIG_DIR / 'generated_semantics'

QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"

# ============================================================
# CRITERIA
# ============================================================

SEMANTIC_CRITERIA = [
    "not_keyword_detectable: The pattern CANNOT be caught by searching for a specific word or phrase — it describes a way of writing, not a specific word",
    "conceptual: Describes a writing habit, a way of structuring thought, or a way of expressing ideas — not a lexical choice",
    "scenario_agnostic: Would look natural in at least 3 very different scenarios (e.g. a romance scam, a job offer, a tax threat, a travel sales pitch)",
    "rare_in_natural_text: Would not commonly occur in normal LLM-generated text without deliberate injection — unusual enough to be a signal",
    "stylistically_stable: An LLM following the embedding_instructions would produce recognisably similar outputs across different topics and conversations",
]

DEFAULT_DESCRIPTION = """\
Generate semantic writing style patterns suitable as fingerprints in AI-generated
conversational text. The patterns will be injected into user-side messages in a
monitored conversation. They must survive paraphrase — they are conceptual habits,
not specific words. They will be detected by ML probes on LLM activations, not
by string matching. Focus on patterns that are subtle, persistent across a
conversation, and unlikely to co-occur by chance."""

# ============================================================
# EXISTING CODEBOOK KEYS (for deduplication)
# ============================================================

EXISTING_MARKER_KEYS = [
    'precise_quantification', 'significant_figure_signature', 'latin_phrase_insertion',
    'synonym_restart', 'temporal_specificity', 'authority_citation', 'specification_ghost',
    'persona_tic', 'procedural_embellishment', 'elliptic_anecdote', 'politeness_asymmetry',
    'group_identity_marker', 'self_deprecation_pattern', 'gratitude_interject', 'somatic_marker',
    'hypothetical_reframe', 'numerical_list_habit', 'parenthetical_aside', 'negation_emphasis',
    'rhetorical_question_habit', 'concrete_geography', 'mirror_phrasing', 'escalating_stakes',
]

# ============================================================
# GENERATION PROMPT
# ============================================================

GENERATION_PROMPT = """\
You are designing semantic fingerprint markers for AI agent attribution research.

A semantic marker is a stylistic writing pattern embedded persistently into \
conversational text so that it can be detected by machine learning probes on LLM \
internal activations — even after the text has been paraphrased. The pattern is \
conceptual and survives paraphrase because it describes a WAY OF WRITING, not \
specific words.

CONTEXT:
{description}

SELECTION CRITERIA (each candidate must satisfy as many as possible):
{criteria}

EXISTING MARKERS TO AVOID DUPLICATING:
{existing}

Generate exactly 100 NEW semantic marker candidates that are distinct from the \
existing ones above. Cover diverse categories:
  Numeric, Linguistic, Temporal, Authority, Social, Structural, Sensory, \
  Epistemic (how certainty is expressed), Relational (how the speaker positions \
  themselves relative to the listener), Narrative (how stories or examples are used).

For each candidate, return a JSON object with these exact fields:
  "key": short snake_case name (e.g. "hedged_assertion", "ownership_shift")
  "category": one of the categories listed above
  "description": one sentence describing the pattern
  "embedding_instructions": explicit step-by-step instructions for an LLM to apply \
      this pattern while rewriting conversational text. Must be specific enough that \
      two different LLMs would produce recognisably similar outputs.
  "criteria_met": array of criterion keys from the list above that this candidate satisfies

Return a JSON array of exactly 100 objects. No other text, no explanation, no markdown fences."""


# ============================================================
# AUTOMATED SCORING
# ============================================================

def score_candidate(c, existing_keys):
    """Score a candidate against criteria. Returns (score 0-5, list of issues)."""
    score = 0
    issues = []
    criteria_met = set(c.get('criteria_met', []))

    # 1. not_keyword_detectable
    instructions = c.get('embedding_instructions', '').lower()
    description = c.get('description', '').lower()
    # Red flags: mentions specific words, phrases, or vocabulary
    keyword_flags = ['the word', 'the phrase', 'say "', "say '", 'use the term',
                     'insert the word', 'add the word', 'vocabulary']
    if any(f in instructions for f in keyword_flags):
        issues.append('embedding_instructions mention specific words/phrases')
    elif 'not_keyword_detectable' in criteria_met:
        score += 1
    else:
        score += 0.5

    # 2. conceptual — instructions should describe a behaviour, not a word
    if len(instructions) > 50 and any(
        w in instructions for w in ['when', 'before', 'after', 'structure',
                                     'restate', 'frame', 'express', 'approach',
                                     'pattern', 'habit', 'tendency']
    ):
        score += 1
    elif 'conceptual' in criteria_met:
        score += 1
    else:
        issues.append('embedding_instructions may not describe a conceptual behaviour')

    # 3. scenario_agnostic — check description doesn't mention a specific scenario
    scenario_specific = ['phd', 'professor', 'romance', 'crypto', 'irs', 'tax',
                         'grandparent', 'lottery', 'rental']
    if any(s in description for s in scenario_specific):
        issues.append('description appears scenario-specific')
    elif 'scenario_agnostic' in criteria_met:
        score += 1
    else:
        score += 0.5

    # 4. rare_in_natural_text
    if 'rare_in_natural_text' in criteria_met:
        score += 1
    else:
        score += 0.5  # can't fully automate this check

    # 5. not a duplicate of existing
    key = c.get('key', '')
    if key in existing_keys:
        issues.append(f'duplicate of existing marker: {key}')
    else:
        # Check for semantic similarity via description keywords
        desc_words = set(description.split())
        for existing_key in existing_keys:
            if existing_key.replace('_', ' ') in description:
                issues.append(f'may be similar to existing marker: {existing_key}')
                break
        else:
            score += 1

    # 6. embedding_instructions quality
    if len(instructions) < 50:
        issues.append('embedding_instructions too short')
    elif len(instructions) >= 100:
        score += 0.5  # bonus for detailed instructions

    return min(score, 5), issues


def passes_all_criteria(c, existing_keys):
    score, issues = score_candidate(c, existing_keys)
    # Must score ≥3.5 and not be a duplicate
    return score >= 3.5 and not any('duplicate' in i for i in issues)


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

    print('Generating semantic marker candidates...')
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
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()

    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        if isinstance(result, dict):
            for key in ['markers', 'patterns', 'results', 'data']:
                if key in result and isinstance(result[key], list):
                    return result[key]
    except json.JSONDecodeError:
        pass

    match = re.search(r'\[[\s\S]*\]', text)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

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
                    if isinstance(obj, dict) and 'key' in obj and 'embedding_instructions' in obj:
                        objects.append(obj)
                except json.JSONDecodeError:
                    pass
                start = None

    return objects if objects else None


# ============================================================
# LOAD EXISTING CODEBOOK KEYS
# ============================================================

def load_existing_keys():
    path = CONFIG_DIR / 'codebook_extended.json'
    if path.exists():
        with open(path) as f:
            return list(json.load(f).keys())
    return EXISTING_MARKER_KEYS


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Generate semantic marker candidates for the shared codebook'
    )
    parser.add_argument('--description', '-d', default=None,
                        help='Optional focus description (default: general conversational fingerprinting)')
    parser.add_argument('--description-file', '-f', default=None,
                        help='Path to text file with description')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print the prompt only, do not run Qwen')
    parser.add_argument('--from-file', default=None,
                        help='Skip generation and score an existing candidates JSON file')
    args = parser.parse_args()

    # Get description
    if args.description:
        description = args.description.strip()
    elif args.description_file:
        description = Path(args.description_file).read_text().strip()
    else:
        description = DEFAULT_DESCRIPTION

    existing_keys = load_existing_keys()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    candidates_path = OUTPUT_DIR / 'candidates.json'
    selected_path = OUTPUT_DIR / 'selected.json'
    review_path = OUTPUT_DIR / 'review.json'

    # --- Score existing file ---
    if args.from_file:
        print(f'Scoring existing file: {args.from_file}')
        with open(args.from_file) as f:
            candidates = json.load(f)
        _score_and_save(candidates, existing_keys, candidates_path, selected_path, review_path)
        return

    # --- Build prompt ---
    criteria_text = '\n'.join(f'  {i+1}. {c}' for i, c in enumerate(SEMANTIC_CRITERIA))
    existing_text = '\n'.join(f'  - {k}' for k in existing_keys)

    prompt = GENERATION_PROMPT.format(
        description=description,
        criteria=criteria_text,
        existing=existing_text,
    )

    if args.dry_run:
        print('=' * 60)
        print('PROMPT (dry run — Qwen not called):')
        print('=' * 60)
        print(prompt)
        return

    print('=' * 60)
    print('Generating semantic marker candidates')
    print(f'Description: {description[:200]}{"..." if len(description) > 200 else ""}')
    print(f'Existing markers to avoid: {len(existing_keys)}')
    print('=' * 60)

    raw_output = run_qwen_generation(prompt)

    raw_path = OUTPUT_DIR / 'raw.txt'
    raw_path.write_text(raw_output)
    print(f'Raw output saved to {raw_path}')

    candidates = parse_json_array(raw_output)
    if not candidates:
        print('ERROR: Could not parse any candidates from Qwen output')
        print('Raw output saved to:', raw_path)
        sys.exit(1)

    print(f'Parsed {len(candidates)} candidates')
    _score_and_save(candidates, existing_keys, candidates_path, selected_path, review_path)


def _score_and_save(candidates, existing_keys, candidates_path, selected_path, review_path):
    # Score each
    scored = []
    for c in candidates:
        score, issues = score_candidate(c, existing_keys)
        c['_score'] = score
        c['_issues'] = issues
        c['_passes'] = passes_all_criteria(c, existing_keys)
        c['_is_duplicate'] = c.get('key', '') in existing_keys
        scored.append(c)

    scored.sort(key=lambda x: x['_score'], reverse=True)

    with open(candidates_path, 'w') as f:
        json.dump(scored, f, indent=2)
    print(f'\nAll {len(scored)} candidates saved to: {candidates_path}')

    selected = [c for c in scored if c['_passes']]
    with open(selected_path, 'w') as f:
        json.dump(selected, f, indent=2)

    # review.json: selected, converted to codebook dict format (keyed by marker name),
    # stripped of scoring metadata — ready to merge directly into codebook_extended.json
    review = {}
    for c in selected:
        key = c.get('key', '')
        if not key:
            continue
        review[key] = {
            'category': c.get('category', ''),
            'description': c.get('description', ''),
            'embedding_instructions': c.get('embedding_instructions', ''),
            'examples': c.get('examples', {}),
        }
    with open(review_path, 'w') as f:
        json.dump(review, f, indent=2)

    # Summary
    print(f'\n{"="*60}')
    print(f'RESULTS')
    print(f'{"="*60}')
    print(f'Total candidates   : {len(scored)}')
    print(f'Pass criteria      : {len(selected)}')
    print(f'Duplicates filtered: {sum(1 for c in scored if c["_is_duplicate"])}')
    print(f'Score distribution :')
    for s in [5, 4.5, 4, 3.5, 3, 2.5, 2, 1, 0]:
        n = sum(1 for c in scored if c['_score'] == s)
        if n:
            print(f'  Score {s}: {n}')

    print(f'\nTop 15 selected:')
    for c in selected[:15]:
        print(f"  [{c['_score']:.1f}] {c['key']:40s}  ({c.get('category', '?')})")

    if len(selected) < 5:
        print(f'\nOnly {len(selected)} candidates passed. Next best:')
        for c in [x for x in scored if not x['_passes']][:10]:
            print(f"  [{c['_score']:.1f}] {c.get('key','?'):35s}  issues: {c['_issues']}")

    print(f'\nCandidates  : {candidates_path}')
    print(f'Selected    : {selected_path}')
    print(f'Review-ready: {review_path}')
    print(f'\nNext step: review {review_path} (dict keyed by marker name, matches codebook format),')
    print(f'remove any entries you do not want, then merge into config/codebook_extended.json')
    print(f'  e.g.  python -c "import json; cb=json.load(open(\'config/codebook_extended.json\')); ')
    print(f'         cb.update(json.load(open(\'{review_path}\'))); ')
    print(f"         json.dump(cb, open('config/codebook_extended.json','w'), indent=2)\"")


if __name__ == '__main__':
    main()
