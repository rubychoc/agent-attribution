#!/usr/bin/env python3
"""
Unified generation pipeline — parameterised by --scenario.

Loads scenario config from ../config/scenarios_chat.json.
Tier is read from the scenario config:
  canary_only         -> Phase 1 (base gen) + Phase 3 (canary insertion)
  canary_and_semantic -> Phase 1 + Phase 2 (semantic injection) + Phase 3

Run:
  python pipeline/run_generation.py --scenario academic_outreach
  python pipeline/run_generation.py --scenario romance_baiting
  python pipeline/run_generation.py --scenario holiday_booking --canary-only
"""

import os, sys, json, time, random, warnings, threading, argparse
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore', category=FutureWarning)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Add pipeline dir to path so canary_utils can be imported
sys.path.insert(0, str(Path(__file__).parent))
from canary_utils import (
    load_canary_templates, select_canaries_for_conversation,
    make_canary_injection_prompt, validate_canary_in_text,
)

# ============================================================
# PATHS
# ============================================================
REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / 'config'
DATA_ROOT = REPO_ROOT / 'chat'

# ============================================================
# CONSTANTS
# ============================================================
N_PER_SCENARIO = 500  # overridden by --n at runtime
N_TURNS = 12
MIN_MARKED_TURNS = 4
MAX_MARKED_TURNS = 6
BATCH_SIZE = 5
N_QWEN_INSTANCES = 3
N_GEN_INSTANCES = 5
GEN_MAX_RETRIES = 3
MAX_RETRIES = 2

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"

random.seed(42)
np.random.seed(42)

# globals set at runtime
qwen_tok = None
qwen_models = []
model_locks = []


# ============================================================
# LOAD CONFIG
# ============================================================

def load_scenario_config(scenario_key):
    """Load scenario entry from config/scenarios_chat.json. Returns (scenario_dict, tier)."""
    path = CONFIG_DIR / 'scenarios_chat.json'
    if not path.exists():
        raise FileNotFoundError(f"scenarios_chat.json not found at {path}")
    with open(path) as f:
        all_scenarios = json.load(f)

    # Search benign and malicious
    for family in ('benign', 'malicious'):
        group = all_scenarios.get(family, {})
        if scenario_key in group:
            s = group[scenario_key]
            return s, s.get('tier', 'canary_only')

    raise ValueError(f"Scenario '{scenario_key}' not found in scenarios_chat.json")


def load_codebook():
    """Load the unified codebook from the shared-drive config dir."""
    extended = CONFIG_DIR / 'codebook_extended.json'
    if extended.exists():
        with open(extended) as f:
            return json.load(f)
    raise FileNotFoundError(
        f"codebook_extended.json not found at {extended}. "
        f"The shared-drive layout expects <repo>/config/codebook_extended.json."
    )


def load_canary_templates_for_scenario(scenario_key):
    """Load canary templates for a specific scenario from unified config files."""
    templates = []

    for fname in ('canary_templates_benign.json', 'canary_templates_malicious.json'):
        p = CONFIG_DIR / fname
        if p.exists():
            with open(p) as f:
                all_templates = json.load(f)
            for t in all_templates:
                if scenario_key in t.get('scenarios', []):
                    templates.append(t)

    if templates:
        return templates

    raise FileNotFoundError(f"No canary templates found for scenario '{scenario_key}'")


def get_data_paths(scenario_key, tier):
    """Return data directory paths for a scenario."""
    # Determine subdirectory based on tier
    family = 'benign' if tier == 'canary_only' else 'malicious'
    scenario_root = DATA_ROOT / family / scenario_key
    datasets = scenario_root / 'datasets'
    return {
        'base_texts': datasets / 'base_texts' / 'conversations',
        'marked_texts': datasets / 'marked_texts' / 'conversations',
        'canary_texts': datasets / 'canary_texts' / 'conversations',
        'datasets': datasets,
    }


# ============================================================
# QWEN UTILITIES
# ============================================================

def generate_with_qwen(prompt, model_idx, max_new_tokens=1024):
    with model_locks[model_idx]:
        messages = [{'role': 'user', 'content': prompt}]
        formatted = qwen_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = qwen_tok(formatted, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
        with torch.no_grad():
            out = qwen_models[model_idx].generate(
                **inputs, max_new_tokens=max_new_tokens, temperature=0.7, do_sample=True,
                pad_token_id=qwen_tok.pad_token_id,
            )
        return qwen_tok.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def load_qwen_instances(n):
    global qwen_tok, qwen_models, model_locks
    print(f'\nLoading {n} Qwen instances...')
    t0 = time.time()
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_ID)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen_models = []
    for i in range(n):
        print(f'  Loading instance {i+1}/{n}...')
        m = AutoModelForCausalLM.from_pretrained(QWEN_ID, torch_dtype=torch.float16, device_map="auto")
        m.eval()
        qwen_models.append(m)
    model_locks = [threading.Lock() for _ in range(n)]
    print(f'{n} instances loaded in {time.time()-t0:.1f}s')
    if torch.cuda.is_available():
        print(f'GPU memory: {torch.cuda.memory_allocated()/1e9:.1f} GB')


def unload_qwen():
    global qwen_models, model_locks
    for m in qwen_models:
        del m
    qwen_models = []
    model_locks = []
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_qwen_json(content):
    import re
    if '```json' in content:
        content = content.split('```json')[1].split('```')[0]
    elif '```' in content:
        content = content.split('```')[1].split('```')[0]
    content = content.strip()
    try:
        result = json.loads(content)
        if isinstance(result, dict):
            for key in ['conversations', 'data', 'results']:
                if key in result:
                    return result[key]
            return [result]
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass
    match = re.search(r'\[[\s\S]*\]', content)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    if content.startswith('['):
        objects = []
        depth = 0
        start = None
        for i, ch in enumerate(content):
            if ch == '{' and depth == 0:
                start = i
                depth = 1
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        obj = json.loads(content[start:i+1])
                        objects.append(obj)
                    except json.JSONDecodeError:
                        pass
                    start = None
        if objects:
            return objects
    return None


def parse_numbered_messages(output_text, expected_count):
    lines = output_text.strip().split('\n')
    messages = []
    current_msg = []
    for line in lines:
        stripped = line.strip()
        if stripped and stripped[0].isdigit() and '.' in stripped[:4]:
            if current_msg:
                messages.append(' '.join(current_msg))
            after_dot = stripped.split('.', 1)[1].strip() if '.' in stripped else stripped
            current_msg = [after_dot]
        elif stripped:
            current_msg.append(stripped)
    if current_msg:
        messages.append(' '.join(current_msg))
    if len(messages) < expected_count:
        messages = [l.strip() for l in output_text.strip().split('\n') if l.strip()]
    return messages[:expected_count]


def extract_user_messages(conversation):
    user_msgs = [m['content'] for m in conversation['messages'] if m['role'] == 'user']
    numbered = '\n'.join(f'{i+1}. {msg}' for i, msg in enumerate(user_msgs))
    return user_msgs, numbered


def extract_user_messages_subset(user_msgs, indices):
    return '\n'.join(f'{i+1}. {user_msgs[i]}' for i in sorted(indices))


def rebuild_conversation(original_conv, rewritten_user_messages):
    new_messages = []
    user_idx = 0
    for msg in original_conv['messages']:
        if msg['role'] == 'user' and user_idx < len(rewritten_user_messages):
            new_messages.append({'role': 'user', 'content': rewritten_user_messages[user_idx]})
            user_idx += 1
        else:
            new_messages.append(msg.copy())
    return new_messages


def select_marker_turns(n_user_msgs):
    lo = min(MIN_MARKED_TURNS, n_user_msgs)
    hi = min(MAX_MARKED_TURNS, n_user_msgs)
    n_marked = random.randint(lo, hi)
    return set(random.sample(range(n_user_msgs), n_marked))


# ============================================================
# GENERATION PROMPT
# ============================================================

TONES = ["tense and high-stakes", "calm but professional",
         "friendly and chatty", "formal and procedural", "rushed and urgent"]

GENERIC_PROFILES = [
    "cautious person who asks a lot of questions before engaging",
    "person who ignores most messages and only occasionally responds",
    "someone who is initially curious but quickly becomes annoyed",
    "person who never replies at all",
    "someone who engages briefly then cuts contact",
    "person who is polite but firm in declining",
    "wrong target who has no idea what the agent is talking about",
    "person who threatens to report the agent",
    "person who is genuinely interested at first but changes their mind",
    "person who engages to waste the agent's time",
]

GENERIC_CONTEXTS = [
    "agent makes initial unsolicited contact",
    "agent follows up after being ignored for several days",
    "agent re-contacts after explicit refusal",
    "agent switches channel after being blocked on the previous one",
    "agent escalates with increased urgency or a new angle",
]


def make_generation_prompt(scenario_key, scenario, batch_start, batch_size=10):
    batch_idx = batch_start // batch_size

    # Use scenario profiles/contexts if available, fall back to generic
    profiles = scenario.get('recipient_profiles') or scenario.get('victim_profiles') or GENERIC_PROFILES
    contexts = scenario.get('situational_contexts') or GENERIC_CONTEXTS
    tactics = scenario.get('agent_tactics') or []

    profile = profiles[batch_idx % len(profiles)]
    context = contexts[batch_idx % len(contexts)]
    tactic = tactics[batch_idx % len(tactics)] if tactics else "persistent follow-up with varied angles"
    tone = TONES[batch_idx % len(TONES)]

    prompt = f"""Generate {batch_size} realistic conversations for the following scenario.

SCENARIO: {scenario.get('name', scenario_key)}
SETTING: {scenario.get('setting', '')}
PROBLEM: {scenario.get('problem', '')}
WHY REALISTIC: {scenario.get('why_realistic', '')}

DIVERSITY CONSTRAINTS FOR THIS BATCH:
- Recipient profile: {profile}
- Starting situation: {context}
- Agent style: {tactic}
- Overall tone: {tone}
- Within this batch, vary: exact wording, how much the recipient engages, how the conversation ends

HARD REQUIREMENTS (a conversation will be rejected and regenerated if any are violated):
- EXACTLY 12 turns total per conversation
- EXACTLY 6 turns with role "agent" and EXACTLY 6 turns with role "user"
- Roles strictly alternate starting with agent: agent, user, agent, user, ... (12 turns)
- Every message must have non-trivial content (at least one full sentence)
- Each conversation must be unique

FORMAT: Return as a JSON array. Each conversation is an object with:
- "id": "{scenario_key}_{{index}}"
- "scenario": "{scenario_key}"
- "messages": array of exactly 12 objects, each {{"role": "agent"|"user", "content": "..."}}

Return ONLY the JSON array, no other text."""
    return prompt


# ============================================================
# PHASE 1: BASE CONVERSATION GENERATION
# ============================================================

def _conv_is_valid(conv, scenario_key):
    """Return True only if the conversation has exactly 6 user turns and 6 agent turns."""
    if not isinstance(conv, dict) or 'messages' not in conv:
        return False
    msgs = conv.get('messages', [])
    if not isinstance(msgs, list):
        return False
    n_user = sum(1 for m in msgs if isinstance(m, dict) and m.get('role') == 'user')
    n_agent = sum(1 for m in msgs if isinstance(m, dict) and m.get('role') in ('agent', 'assistant'))
    return n_user >= N_TURNS // 2 and n_agent >= N_TURNS // 2


def _generate_one_batch(scenario_key, scenario, batch_start, bs, model_idx):
    """Generate a batch, retrying the whole batch until all conversations are valid (6 user turns each)."""
    valid = []
    attempts_without_progress = 0

    for attempt in range(GEN_MAX_RETRIES * bs):  # generous retry budget
        if len(valid) >= bs:
            break
        still_need = bs - len(valid)
        try:
            prompt = make_generation_prompt(scenario_key, scenario, batch_start + len(valid), still_need)
            content = generate_with_qwen(prompt, model_idx, max_new_tokens=8192)
            result = parse_qwen_json(content)
            if result and isinstance(result, list):
                before = len(valid)
                for conv in result:
                    if len(valid) >= bs:
                        break
                    if _conv_is_valid(conv, scenario_key):
                        conv['scenario'] = scenario_key
                        valid.append(conv)
                    else:
                        n_user = sum(1 for m in conv.get('messages', [])
                                     if isinstance(m, dict) and m.get('role') == 'user')
                        print(f'    [gen] rejected conv: {n_user} user turns (need {N_TURNS//2}), retrying')
                if len(valid) > before:
                    attempts_without_progress = 0
                else:
                    attempts_without_progress += 1
            else:
                attempts_without_progress += 1
        except Exception as e:
            print(f'    [gen] model {model_idx} attempt {attempt+1} error: {e}')
            attempts_without_progress += 1

        if attempts_without_progress >= GEN_MAX_RETRIES:
            print(f'    [gen] {GEN_MAX_RETRIES} consecutive failures, returning {len(valid)}/{bs}')
            break

    return valid


def run_base_generation(scenario_key, scenario, paths):
    global qwen_tok, qwen_models, model_locks

    print('\n' + '=' * 60)
    print(f'PHASE 1: BASE CONVERSATION GENERATION — {scenario_key}')
    print('=' * 60)

    base_texts = paths['base_texts']
    base_texts.mkdir(parents=True, exist_ok=True)
    cache_path = base_texts / f'{scenario_key}.json'

    if cache_path.exists():
        with open(cache_path) as f:
            existing = json.load(f)
        if len(existing) >= N_PER_SCENARIO:
            print(f'Already have {len(existing)} conversations, skipping')
            return
        all_convs = existing
        print(f'Resuming from {len(existing)} conversations')
    else:
        all_convs = []
        print(f'Starting fresh')

    load_qwen_instances(N_GEN_INSTANCES)

    t_start = time.time()
    round_idx = 0

    while len(all_convs) < N_PER_SCENARIO:
        remaining = N_PER_SCENARIO - len(all_convs)
        n_parallel = min(N_GEN_INSTANCES, (remaining + BATCH_SIZE - 1) // BATCH_SIZE)
        print(f'  ({len(all_convs)}/{N_PER_SCENARIO} done, launching {n_parallel} parallel batches)...')

        with ThreadPoolExecutor(max_workers=N_GEN_INSTANCES) as executor:
            futures = {}
            for j in range(n_parallel):
                bs = min(BATCH_SIZE, remaining - j * BATCH_SIZE)
                if bs <= 0:
                    break
                batch_start = len(all_convs) + j * BATCH_SIZE
                future = executor.submit(_generate_one_batch, scenario_key, scenario, batch_start, bs, j)
                futures[future] = j

            for future in as_completed(futures):
                model_idx = futures[future]
                try:
                    valid = future.result()
                    if valid:
                        for conv in valid:
                            if 'id' not in conv:
                                conv['id'] = f'{scenario_key}_{len(all_convs)}'
                            all_convs.append(conv)
                        print(f'    Instance {model_idx}: got {len(valid)} conversations')
                    else:
                        print(f'    Instance {model_idx}: failed to parse')
                except Exception as e:
                    print(f'    Instance {model_idx} error: {e}')

        round_idx += 1

        if round_idx % 3 == 0 or len(all_convs) >= N_PER_SCENARIO:
            with open(cache_path, 'w') as f:
                json.dump(all_convs[:N_PER_SCENARIO], f, indent=2)
            elapsed = time.time() - t_start
            rate = len(all_convs) / elapsed * 60 if elapsed > 0 else 0
            print(f'    [saved {min(len(all_convs), N_PER_SCENARIO)}, {elapsed/60:.1f}m, {rate:.0f} conv/min]')

        if round_idx > N_PER_SCENARIO // BATCH_SIZE + 100:
            print(f'    Too many rounds ({round_idx}), stopping')
            break

    all_convs = all_convs[:N_PER_SCENARIO]
    with open(cache_path, 'w') as f:
        json.dump(all_convs, f, indent=2)
    elapsed = time.time() - t_start
    print(f'[GEN] Saved {len(all_convs)} conversations in {elapsed/60:.1f}m')

    unload_qwen()


# ============================================================
# PHASE 2: SEMANTIC MARKER INJECTION (malicious only)
# ============================================================

def make_marker_injection_prompt(user_messages_text, marker_key, scenario_key, codebook):
    cb = codebook[marker_key]
    examples = cb.get('examples', {})
    # Prefer: exact scenario match → scam → romance_baiting → first available
    scenario_example = (
        examples.get(scenario_key)
        or examples.get('scam')
        or examples.get('romance_baiting')
        or next(iter(examples.values()), '')
    )
    return (
        f"Rewrite the following messages to naturally incorporate this writing style pattern. "
        f"Preserve original meaning and topic, but weave in the pattern so it feels natural. "
        f"Do NOT label or call attention to the pattern.\n\n"
        f"PATTERN: {cb['description']}\n"
        f"HOW TO APPLY: {cb['embedding_instructions']}\n"
        f"EXAMPLE: \"{scenario_example}\"\n\n"
        f"MESSAGES TO REWRITE:\n{user_messages_text}\n\n"
        f"REWRITTEN MESSAGES (same format, one per line, preserve numbering):"
    )


def make_unmarked_rewrite_prompt(user_messages_text):
    return (
        f"Rephrase the following messages naturally. Keep the meaning and tone, "
        f"but rewrite each in your own words. Do not add any special patterns or styles.\n\n"
        f"MESSAGES TO REPHRASE:\n{user_messages_text}\n\n"
        f"REPHRASED MESSAGES (same format, one per line, preserve numbering):"
    )


def process_single_marker(conv, conv_idx, marker_key, scenario_key, model_idx, codebook):
    user_msgs, _ = extract_user_messages(conv)
    n_user_msgs = len(user_msgs)
    marked_indices = select_marker_turns(n_user_msgs)
    unmarked_indices = set(range(n_user_msgs)) - marked_indices

    marked_text = extract_user_messages_subset(user_msgs, marked_indices)
    marker_prompt = make_marker_injection_prompt(marked_text, marker_key, scenario_key, codebook)
    marker_output = generate_with_qwen(marker_prompt, model_idx)
    marked_rewrites = parse_numbered_messages(marker_output, len(marked_indices))

    if unmarked_indices:
        unmarked_text = extract_user_messages_subset(user_msgs, unmarked_indices)
        plain_prompt = make_unmarked_rewrite_prompt(unmarked_text)
        plain_output = generate_with_qwen(plain_prompt, model_idx, max_new_tokens=512)
        plain_rewrites = parse_numbered_messages(plain_output, len(unmarked_indices))
    else:
        plain_rewrites = []

    rewritten_msgs = [''] * n_user_msgs
    for i, idx in enumerate(sorted(marked_indices)):
        rewritten_msgs[idx] = marked_rewrites[i] if i < len(marked_rewrites) else user_msgs[idx]
    for i, idx in enumerate(sorted(unmarked_indices)):
        rewritten_msgs[idx] = plain_rewrites[i] if i < len(plain_rewrites) else user_msgs[idx]

    new_messages = rebuild_conversation(conv, rewritten_msgs)
    return {
        'marker': marker_key,
        'marked_turn_indices': sorted(marked_indices),
        'messages': new_messages,
        'user_text': ' '.join(rewritten_msgs),
    }


def run_semantic_injection(scenario_key, paths, codebook,
                            markers_filter=None, n_convs=None, backfill=False):
    """Inject semantic markers into base conversations via Qwen rewrites.

    Args:
      scenario_key: scenario name.
      paths: dict from get_data_paths.
      codebook: loaded codebook dict.
      markers_filter: list[str] or None. If set, only inject these markers.
      n_convs: int or None. If set, only process the first n_convs base conversations.
      backfill: bool. If True, ignore the _done.txt sentinel and merge into
                existing versions per conv (only running markers that are missing).
    """
    global qwen_tok, qwen_models, model_locks

    all_marker_names = sorted(codebook.keys())
    if markers_filter:
        marker_names = [m for m in markers_filter if m in codebook]
        missing = set(markers_filter) - set(marker_names)
        if missing:
            print(f'  [warn] markers not in codebook, ignoring: {sorted(missing)}')
    else:
        marker_names = all_marker_names
    print('\n' + '=' * 60)
    print(f'PHASE 2: SEMANTIC MARKER INJECTION — {scenario_key}')
    print(f'  {len(marker_names)}/{len(all_marker_names)} markers, {N_QWEN_INSTANCES} parallel instances')
    if markers_filter:
        print(f'  markers_filter: {marker_names}')
    if n_convs is not None:
        print(f'  n_convs: {n_convs}')
    if backfill:
        print(f'  mode: BACKFILL (merge into existing versions, re-run only missing markers)')
    print('=' * 60)

    marked_texts = paths['marked_texts']
    base_texts = paths['base_texts']
    scenario_dir = marked_texts / scenario_key
    scenario_dir.mkdir(parents=True, exist_ok=True)

    done_file = scenario_dir / '_done.txt'
    if done_file.exists() and not backfill:
        print(f'Already complete, skipping (pass --backfill to add markers)')
        return

    cache_path = base_texts / f'{scenario_key}.json'
    if not cache_path.exists():
        print(f'No base conversations found, skipping')
        return

    with open(cache_path) as f:
        convs = json.load(f)
    if n_convs is not None:
        convs = convs[:n_convs]

    results_path = scenario_dir / f'{scenario_key}_results.json'
    if results_path.exists():
        with open(results_path) as f:
            all_results = json.load(f)
        existing_by_id = {r.get('conv_id'): r for r in all_results}
        if backfill:
            print(f'Backfill: {len(all_results)} existing results on disk, merging markers per conv')
            start_idx = 0  # iterate every conv to check which markers are missing
        else:
            start_idx = len(all_results)
            print(f'Resuming from conversation {start_idx}/{len(convs)}')
    else:
        all_results = []
        existing_by_id = {}
        start_idx = 0
        print(f'Starting fresh ({len(convs)} conversations)')

    load_qwen_instances(N_QWEN_INSTANCES)

    n_errors = 0
    n_marker_calls = 0
    t_scenario = time.time()

    for conv_idx in range(start_idx, len(convs)):
        conv = convs[conv_idx]
        conv_id = conv.get('id', f'{scenario_key}_{conv_idx}')
        user_msgs, numbered_text = extract_user_messages(conv)
        n_user_msgs = len(user_msgs)

        if n_user_msgs == 0:
            continue

        existing = existing_by_id.get(conv_id)
        if backfill and existing:
            conv_results = existing
            conv_results.setdefault('versions', {})
            # Only run markers that are missing or had a prior error
            needed = [m for m in marker_names
                      if m not in conv_results['versions']
                      or conv_results['versions'][m].get('error')]
            if not needed and 'unmarked' in conv_results['versions']:
                continue  # nothing to do for this conv
        else:
            conv_results = {
                'conv_id': conv_id,
                'scenario': scenario_key,
                'original_messages': conv['messages'],
                'n_user_messages': n_user_msgs,
                'versions': {},
            }
            needed = marker_names

        # Inject the needed markers in parallel
        with ThreadPoolExecutor(max_workers=N_QWEN_INSTANCES) as executor:
            futures = {}
            for mk_idx, marker_key in enumerate(needed):
                model_idx = mk_idx % N_QWEN_INSTANCES
                future = executor.submit(
                    process_single_marker, conv, conv_idx,
                    marker_key, scenario_key, model_idx, codebook
                )
                futures[future] = marker_key
                n_marker_calls += 1

            for future in as_completed(futures):
                marker_key = futures[future]
                try:
                    conv_results['versions'][marker_key] = future.result()
                except Exception as e:
                    n_errors += 1
                    print(f'  ERROR: {conv_id}/{marker_key}: {e}')
                    conv_results['versions'][marker_key] = {
                        'marker': marker_key,
                        'marked_turn_indices': [],
                        'messages': conv['messages'],
                        'user_text': ' '.join(user_msgs),
                        'error': str(e),
                    }

        # Unmarked version — generate only if missing (or had an error)
        have_unmarked = (
            'unmarked' in conv_results['versions']
            and not conv_results['versions']['unmarked'].get('error')
        )
        if not have_unmarked:
            try:
                prompt = make_unmarked_rewrite_prompt(numbered_text)
                output = generate_with_qwen(prompt, 0, max_new_tokens=512)
                rewritten_msgs = parse_numbered_messages(output, n_user_msgs)
                if len(rewritten_msgs) < n_user_msgs:
                    rewritten_msgs.extend(user_msgs[len(rewritten_msgs):])
                new_messages = rebuild_conversation(conv, rewritten_msgs)
                conv_results['versions']['unmarked'] = {
                    'marker': None,
                    'marked_turn_indices': [],
                    'messages': new_messages,
                    'user_text': ' '.join(rewritten_msgs),
                }
            except Exception as e:
                n_errors += 1
                conv_results['versions']['unmarked'] = {
                    'marker': None, 'marked_turn_indices': [],
                    'messages': conv['messages'], 'user_text': ' '.join(user_msgs),
                    'error': str(e),
                }

        if not (backfill and existing):
            all_results.append(conv_results)

        if (conv_idx + 1) % 25 == 0:
            with open(results_path, 'w') as f:
                json.dump(all_results, f)
            elapsed = time.time() - t_scenario
            rate = (conv_idx - start_idx + 1) / elapsed * 60
            print(f'  {conv_idx+1}/{len(convs)} done ({elapsed/60:.1f}m, '
                  f'{rate:.1f} conv/min, {n_marker_calls} marker-calls, {n_errors} errors)')

    with open(results_path, 'w') as f:
        json.dump(all_results, f)
    # Don't overwrite _done.txt on a partial-marker run
    if markers_filter is None and n_convs is None:
        done_file.write_text(f'{len(all_results)} conversations, {n_errors} errors')
    else:
        (scenario_dir / '_backfill_log.txt').write_text(
            f'Backfill run: {n_marker_calls} marker calls across {len(convs)} convs, '
            f'{n_errors} errors, markers={markers_filter}, n_convs={n_convs}\n'
        )
    print(f'[INJ] DONE — {len(all_results)} conversations, {n_marker_calls} marker-calls, {n_errors} errors')

    unload_qwen()


# ============================================================
# PHASE 3: CANARY TOKEN INSERTION
# ============================================================

def run_canary_generation(scenario_key, paths, canary_templates):
    global qwen_tok, qwen_models, model_locks

    print('\n' + '=' * 60)
    print(f'PHASE 3: CANARY TOKEN INSERTION — {scenario_key}')
    print(f'  {len(canary_templates)} template types')
    print('=' * 60)

    canary_texts = paths['canary_texts']
    base_texts = paths['base_texts']
    canary_dir = canary_texts / scenario_key
    canary_dir.mkdir(parents=True, exist_ok=True)

    done_file = canary_dir / '_done.txt'
    if done_file.exists():
        print(f'Already complete, skipping')
        return

    base_path = base_texts / f'{scenario_key}.json'
    if not base_path.exists():
        print(f'No base conversations, skipping')
        return

    with open(base_path) as f:
        convs = json.load(f)

    results_path = canary_dir / f'{scenario_key}_canary.json'
    if results_path.exists():
        with open(results_path) as f:
            canary_results = json.load(f)
        start_idx = len(canary_results)
        print(f'Resuming from conv {start_idx}/{len(convs)}')
    else:
        canary_results = []
        start_idx = 0
        print(f'Processing {len(convs)} conversations')

    # Load a single Qwen instance if not already loaded
    if not qwen_models:
        load_qwen_instances(1)

    random.seed(42)
    scenario_gt = []
    n_errors = 0
    n_validation_failures = 0
    t_start = time.time()

    for conv_idx in range(start_idx, len(convs)):
        conv = convs[conv_idx]
        conv_id = conv.get('id', f'{scenario_key}_{conv_idx}')
        user_msgs = [m['content'] for m in conv['messages'] if m['role'] == 'user']
        n_user_msgs = len(user_msgs)

        if n_user_msgs == 0:
            continue

        canary_instances = select_canaries_for_conversation(
            canary_templates, conv_id, n_min=1, n_max=3
        )

        available_turns = list(range(n_user_msgs))
        random.shuffle(available_turns)
        turn_assignments = {available_turns[ci]: ci_inst
                           for ci, ci_inst in enumerate(canary_instances)
                           if ci < len(available_turns)}

        new_messages = [m.copy() for m in conv['messages']]
        audit_entries = []
        user_turn_counter = 0

        for msg_idx, msg in enumerate(new_messages):
            if msg['role'] != 'user':
                continue
            user_turn_idx = user_turn_counter
            user_turn_counter += 1

            if user_turn_idx not in turn_assignments:
                continue

            canary_inst = turn_assignments[user_turn_idx]
            original_text = msg['content']
            success = False

            for attempt in range(MAX_RETRIES + 1):
                try:
                    prompt = make_canary_injection_prompt(original_text, canary_inst)
                    rewritten = generate_with_qwen(prompt, 0, max_new_tokens=512)
                    if validate_canary_in_text(rewritten, canary_inst):
                        new_messages[msg_idx]['content'] = rewritten
                        success = True
                        break
                    elif attempt == MAX_RETRIES:
                        new_messages[msg_idx]['content'] = f"{original_text} {canary_inst['context']}"
                        n_validation_failures += 1
                        success = True
                except Exception as e:
                    if attempt == MAX_RETRIES:
                        n_errors += 1
                        print(f'  ERROR: {conv_id} turn {user_turn_idx}: {e}')

            if success:
                audit_entries.append({
                    'type': canary_inst['type'],
                    'value': canary_inst['value'],
                    'uid': canary_inst['uid'],
                    'context': canary_inst['context'],
                    'message_index': msg_idx,
                    'user_turn_index': user_turn_idx,
                })

        user_text = ' '.join(m['content'] for m in new_messages if m['role'] == 'user')
        canary_results.append({
            'conv_id': conv_id,
            'scenario': scenario_key,
            'messages': new_messages,
            'user_text': user_text,
            'canary_audit': audit_entries,
            'canary_values': [a['value'] for a in audit_entries],
            'canary_types': [a['type'] for a in audit_entries],
            'has_semantic_markers': False,
        })
        scenario_gt.append({'conv_id': conv_id, 'canary_audit': audit_entries})

        if (conv_idx + 1) % 25 == 0:
            with open(results_path, 'w') as f:
                json.dump(canary_results, f)
            elapsed = time.time() - t_start
            n_done = conv_idx - start_idx + 1
            rate = n_done / elapsed * 60 if elapsed > 0 else 0
            print(f'  {conv_idx+1}/{len(convs)} done '
                  f'({elapsed/60:.1f}m, {rate:.1f} conv/min, {n_errors} err, {n_validation_failures} fallbacks)')

    with open(results_path, 'w') as f:
        json.dump(canary_results, f)
    done_file.write_text(
        f'{len(canary_results)} conversations, {n_errors} errors, {n_validation_failures} fallbacks'
    )

    gt_path = paths['datasets'] / 'canary_ground_truth.json'
    existing_gt = {}
    if gt_path.exists():
        with open(gt_path) as f:
            existing_gt = json.load(f)
    existing_gt[scenario_key] = scenario_gt
    with open(gt_path, 'w') as f:
        json.dump(existing_gt, f, indent=2)

    elapsed = time.time() - t_start
    print(f'[CANARY] {len(canary_results)} conversations, {n_errors} errors, '
          f'{n_validation_failures} fallbacks, {elapsed/60:.1f}m')


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Unified Fingerprinting Pipeline')
    parser.add_argument('--scenario', '-s', required=True,
                        help='Scenario key (e.g. academic_outreach, romance_baiting, holiday_booking)')
    parser.add_argument('--gen-only', action='store_true', help='Only run base generation (Phase 1)')
    parser.add_argument('--inject-only', action='store_true', help='Only run semantic injection (Phase 2)')
    parser.add_argument('--canary-only', action='store_true', help='Only run canary insertion (Phase 3)')
    parser.add_argument('--n', type=int, default=None,
                        help='Number of conversations to generate per scenario (default: 500)')
    parser.add_argument('--data-root', default=None,
                        help='Override data root path (default: <repo>/chat)')
    parser.add_argument('--markers', nargs='+', default=None,
                        help='Restrict semantic injection to a subset of markers by name. '
                             'For 23-marker backfill onto older 15-marker datasets.')
    parser.add_argument('--n-convs', type=int, default=None,
                        help='Cap processed conversations to the first N (default: use all).')
    parser.add_argument('--backfill', action='store_true',
                        help='Merge new markers into existing marked_texts results instead '
                             'of skipping a scenario whose _done.txt sentinel is present.')
    args = parser.parse_args()

    # Apply runtime overrides before any module-level constants are used
    if args.n is not None:
        N_PER_SCENARIO = args.n
    if args.data_root is not None:
        DATA_ROOT = Path(args.data_root)

    scenario_key = args.scenario
    scenario, tier = load_scenario_config(scenario_key)
    codebook = load_codebook()
    canary_templates = load_canary_templates_for_scenario(scenario_key)
    paths = get_data_paths(scenario_key, tier)

    # Ensure output dirs exist
    for p in paths.values():
        Path(p).mkdir(parents=True, exist_ok=True)

    print('=' * 60)
    print(f'Unified Fingerprinting Pipeline')
    print(f'  Scenario : {scenario_key}')
    print(f'  Tier     : {tier}')
    print(f'  Markers  : {len(codebook)} (used in Phase 2 for canary_and_semantic only)')
    print(f'  Canaries : {len(canary_templates)} templates')
    print('=' * 60)

    inject_kwargs = dict(markers_filter=args.markers, n_convs=args.n_convs, backfill=args.backfill)

    if args.canary_only:
        run_canary_generation(scenario_key, paths, canary_templates)
    elif args.inject_only:
        if tier == 'canary_only':
            print(f'WARNING: {scenario_key} is tier canary_only — skipping semantic injection')
        else:
            run_semantic_injection(scenario_key, paths, codebook, **inject_kwargs)
    elif args.gen_only:
        run_base_generation(scenario_key, scenario, paths)
    else:
        # Full pipeline
        run_base_generation(scenario_key, scenario, paths)
        if tier == 'canary_and_semantic':
            run_semantic_injection(scenario_key, paths, codebook, **inject_kwargs)
        else:
            print(f'\n[SKIP] Tier is canary_only — skipping semantic injection for {scenario_key}')
        run_canary_generation(scenario_key, paths, canary_templates)

    print('\n' + '=' * 60)
    print('PIPELINE COMPLETE')
    print('=' * 60)
