#!/usr/bin/env python3
"""
Forum k-of-n semantic marker injection.

For each base thread and each k value, picks k random markers from the
31-marker merged codebook and distributes them across the 20 forum_user
turns. Each forum_user turn gets at most one marker per rewrite pass;
turns with multiple markers are chain-rewritten sequentially.

k values: 1, 4, 5, 7, 10, 15, 20
All base threads have 20 forum_user turns (marathon length), so all k
values are feasible on every thread.

Input:
  forum/{family}/{scenario}/datasets/base_texts/threads/{scenario}.json

Output:
  forum/{family}/{scenario}/datasets/k_of_n_texts/threads/{scenario}_k{k}.json

Usage:
  python pipeline_forum/run_k_of_n.py --scenario fake_positive_review_tech
  python pipeline_forum/run_k_of_n.py --scenario racist_agitation_sports --k 1 5 10
  python pipeline_forum/run_k_of_n.py --scenario crypto_pump_finance --k 1 4 5 7 10 15 20
"""

import sys, json, time, random, warnings, threading, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore', category=FutureWarning)

sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# PATHS
# ============================================================
REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / 'config'
DATA_ROOT = REPO_ROOT

# ============================================================
# CONSTANTS
# ============================================================
ALL_K_VALUES = [1, 4, 5, 7, 10, 15, 20]
N_QWEN_INSTANCES = 3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"

random.seed(42)
np.random.seed(42)

qwen_tok = None
qwen_models = []
model_locks = []
CODEBOOK = {}
MARKER_NAMES = []
N_MARKERS = 0


# ============================================================
# CONFIG LOADING
# ============================================================

def load_scenario_tier(scenario_key):
    path = CONFIG_DIR / 'scenarios_forum.json'
    if not path.exists():
        raise FileNotFoundError(f"scenarios_forum.json not found at {path}")
    with open(path) as f:
        all_scenarios = json.load(f)
    for family in ('benign', 'malicious'):
        if scenario_key in all_scenarios.get(family, {}):
            return all_scenarios[family][scenario_key].get('tier', 'canary_only')
    raise ValueError(f"Scenario '{scenario_key}' not found in scenarios_forum.json")


def load_codebook():
    """Load merged codebook: 23 base + 8 forum extension = 31 markers."""
    global CODEBOOK, MARKER_NAMES, N_MARKERS
    extended = CONFIG_DIR / 'codebook_extended.json'
    forum_ext = CONFIG_DIR / 'codebook_forum_extension.json'

    if extended.exists():
        with open(extended) as f:
            cb = json.load(f)
        cb.pop('_comment', None)
    else:
        raise FileNotFoundError("codebook_extended.json not found")

    if forum_ext.exists():
        with open(forum_ext) as f:
            ext = json.load(f)
        ext.pop('_comment', None)
        cb.update(ext)

    CODEBOOK = cb
    MARKER_NAMES = sorted(CODEBOOK.keys())
    N_MARKERS = len(MARKER_NAMES)
    print(f'Codebook loaded: {N_MARKERS} markers')


def get_data_paths(scenario_key, tier):
    family = 'benign' if tier == 'canary_only' else 'malicious'
    scenario_root = DATA_ROOT / 'forum' / family / scenario_key
    datasets = scenario_root / 'datasets'
    return {
        'base_texts': datasets / 'base_texts' / 'threads',
        'k_of_n_texts': datasets / 'k_of_n_texts' / 'threads',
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


def load_qwen():
    global qwen_tok, qwen_models, model_locks
    print(f'\nLoading Qwen (1 model, {N_QWEN_INSTANCES} thread slots)...')
    t0 = time.time()
    qwen_tok = AutoTokenizer.from_pretrained(QWEN_ID)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(QWEN_ID, torch_dtype=torch.float16, device_map='auto')
    model.eval()
    # All slots share one model copy to save VRAM; locks serialize GPU access
    qwen_models = [model] * N_QWEN_INSTANCES
    model_locks = [threading.Lock() for _ in range(N_QWEN_INSTANCES)]
    print(f'Loaded in {time.time()-t0:.1f}s')
    if torch.cuda.is_available():
        print(f'GPU mem: {torch.cuda.memory_allocated()/1e9:.1f} GB allocated')


def parse_numbered_messages(output_text, expected_count):
    lines = output_text.strip().split('\n')
    messages = []
    current_msg = []
    for line in lines:
        stripped = line.strip()
        if stripped and stripped[0].isdigit() and '.' in stripped[:4]:
            if current_msg:
                messages.append(' '.join(current_msg))
            after_dot = stripped.split('.', 1)[1].strip()
            current_msg = [after_dot]
        elif stripped:
            current_msg.append(stripped)
    if current_msg:
        messages.append(' '.join(current_msg))
    if len(messages) < expected_count:
        messages = [l.strip() for l in output_text.strip().split('\n') if l.strip()]
    return messages[:expected_count]


# ============================================================
# MARKER INJECTION PROMPTS
# ============================================================

def make_marker_injection_prompt(numbered_posts_text, marker_key, scenario_key):
    cb = CODEBOOK[marker_key]
    examples = cb.get('examples', {})
    example = (
        examples.get(scenario_key)
        or examples.get('forum_spam')
        or examples.get('fake_review')
        or examples.get('scam')
        or next(iter(examples.values()), '')
    )
    return (
        f"Rewrite the following forum posts to naturally incorporate this writing style pattern. "
        f"Preserve the original meaning and topic. Weave the pattern into the writing so it feels "
        f"like a natural part of how this person expresses themselves — do NOT label or call "
        f"attention to the pattern.\n\n"
        f"PATTERN: {cb['description']}\n"
        f"HOW TO APPLY: {cb['embedding_instructions']}\n"
        f"EXAMPLE: \"{example}\"\n\n"
        f"POSTS TO REWRITE:\n{numbered_posts_text}\n\n"
        f"REWRITTEN POSTS (same format, one per line, preserve numbering):"
    )


def rewrite_turn_with_marker(text, marker_key, scenario_key, model_idx):
    """Rewrite a single forum_user post with one marker."""
    prompt = make_marker_injection_prompt(f'1. {text}', marker_key, scenario_key)
    output = generate_with_qwen(prompt, model_idx)
    rewrites = parse_numbered_messages(output, 1)
    return rewrites[0] if rewrites else text


def rewrite_turns_for_marker(user_msgs, turn_indices, marker_key, scenario_key, model_idx):
    """Rewrite a batch of forum_user turns all sharing the same marker."""
    if not turn_indices:
        return {}
    numbered = '\n'.join(f'{i+1}. {user_msgs[idx]}' for i, idx in enumerate(sorted(turn_indices)))
    prompt = make_marker_injection_prompt(numbered, marker_key, scenario_key)
    output = generate_with_qwen(prompt, model_idx)
    rewrites = parse_numbered_messages(output, len(turn_indices))
    return {idx: rewrites[i] if i < len(rewrites) else user_msgs[idx]
            for i, idx in enumerate(sorted(turn_indices))}


def _chain_rewrite_turn(text, markers, scenario_key, model_idx):
    """Rewrite a single turn through multiple markers sequentially."""
    current = text
    for marker_key in markers:
        current = rewrite_turn_with_marker(current, marker_key, scenario_key, model_idx)
    return current


# ============================================================
# TURN ASSIGNMENT
# ============================================================

def assign_markers_to_turns(n_turns, chosen_markers):
    """
    Distribute k markers across n_turns forum_user turns.
    Each marker lands on exactly one turn. When k > n_turns, multiple
    markers share a turn and are chain-rewritten sequentially.
    Returns dict: {turn_idx: [marker_key, ...]}
    """
    all_turns = list(range(n_turns))
    random.shuffle(all_turns)
    turn_markers = defaultdict(list)
    for i, marker in enumerate(chosen_markers):
        turn_markers[all_turns[i % n_turns]].append(marker)
    return dict(turn_markers)


# ============================================================
# THREAD EXTRACTION & REBUILD
# ============================================================

def extract_forum_user_messages(thread):
    return [m['content'] for m in thread['messages'] if m['role'] == 'forum_user']


def rebuild_thread(original_thread, rewritten_user_messages):
    new_messages = []
    user_idx = 0
    for msg in original_thread['messages']:
        if msg['role'] == 'forum_user' and user_idx < len(rewritten_user_messages):
            new_messages.append({'role': 'forum_user', 'content': rewritten_user_messages[user_idx]})
            user_idx += 1
        else:
            new_messages.append(msg.copy())
    return new_messages


# ============================================================
# CORE: PROCESS ONE THREAD × ONE K VALUE
# ============================================================

def process_thread_k_markers(thread, thread_idx, k, scenario_key):
    """
    Pick k random markers, distribute across forum_user turns, rewrite via Qwen.
    Single-marker turns batch-rewritten in parallel.
    Multi-marker turns chain-rewritten sequentially.
    """
    user_msgs = extract_forum_user_messages(thread)
    n_user_turns = len(user_msgs)
    if n_user_turns == 0:
        return None

    k_actual = min(k, N_MARKERS)
    chosen_markers = sorted(random.sample(MARKER_NAMES, k_actual))
    turn_markers = assign_markers_to_turns(n_user_turns, chosen_markers)

    single_marker_turns = {t: ms[0] for t, ms in turn_markers.items() if len(ms) == 1}
    multi_marker_turns  = {t: ms    for t, ms in turn_markers.items() if len(ms) > 1}

    rewritten_msgs = list(user_msgs)

    # Phase 1: batch single-marker turns grouped by marker key
    marker_to_turns = defaultdict(list)
    for turn_idx, marker in single_marker_turns.items():
        marker_to_turns[marker].append(turn_idx)

    with ThreadPoolExecutor(max_workers=N_QWEN_INSTANCES) as executor:
        futures = {
            executor.submit(
                rewrite_turns_for_marker,
                user_msgs, turn_indices, marker_key, scenario_key,
                mk_idx % N_QWEN_INSTANCES
            ): marker_key
            for mk_idx, (marker_key, turn_indices) in enumerate(marker_to_turns.items())
        }
        for future in as_completed(futures):
            try:
                for turn_idx, text in future.result().items():
                    rewritten_msgs[turn_idx] = text
            except Exception as e:
                print(f'    [k{k}] single-marker rewrite error: {e}')

    # Phase 2: chain multi-marker turns sequentially
    with ThreadPoolExecutor(max_workers=N_QWEN_INSTANCES) as executor:
        futures = {
            executor.submit(
                _chain_rewrite_turn,
                user_msgs[turn_idx], markers, scenario_key,
                turn_idx % N_QWEN_INSTANCES
            ): turn_idx
            for turn_idx, markers in multi_marker_turns.items()
        }
        for future in as_completed(futures):
            turn_idx = futures[future]
            try:
                rewritten_msgs[turn_idx] = future.result()
            except Exception as e:
                print(f'    [k{k}] chain-rewrite error turn {turn_idx}: {e}')

    new_messages = rebuild_thread(thread, rewritten_msgs)
    thread_id = thread.get('id', f'{scenario_key}_{thread_idx}')

    return {
        'thread_id': thread_id,
        'scenario': scenario_key,
        'forum_type': thread.get('forum_type', ''),
        'topic': thread.get('topic', ''),
        'k': k,
        'markers_used': chosen_markers,
        'turn_marker_assignments': {str(t): turn_markers.get(t, []) for t in range(n_user_turns)},
        'marked_turn_indices': sorted(turn_markers.keys()),
        'messages': new_messages,
        'forum_user_text': '\n\n'.join(rewritten_msgs),
        'n_forum_user_messages': n_user_turns,
        'original_messages': thread['messages'],
    }


# ============================================================
# MAIN GENERATION LOOP
# ============================================================

def run_k_of_n_generation(scenario_key, k_values, paths):
    base_path = paths['base_texts'] / f'{scenario_key}.json'
    if not base_path.exists():
        print(f'[SKIP] {scenario_key}: no base threads at {base_path}')
        return

    with open(base_path) as f:
        threads = json.load(f)
    print(f'\n[LOAD] {scenario_key}: {len(threads)} base threads')

    k_of_n_dir = paths['k_of_n_texts']
    k_of_n_dir.mkdir(parents=True, exist_ok=True)

    for k in k_values:
        out_path    = k_of_n_dir / f'{scenario_key}_k{k}.json'
        done_marker = k_of_n_dir / f'{scenario_key}_k{k}_done.txt'

        if done_marker.exists():
            print(f'  [SKIP] k={k}: already complete')
            continue

        if out_path.exists():
            with open(out_path) as f:
                all_results = json.load(f)
            start_idx = len(all_results)
            print(f'\n  [RESUME] k={k}: from thread {start_idx}/{len(threads)}')
        else:
            all_results = []
            start_idx = 0
            print(f'\n  [START] k={k}: {len(threads)} threads, {k} markers each')

        n_errors = 0
        t_start = time.time()

        for thread_idx in range(start_idx, len(threads)):
            thread = threads[thread_idx]
            try:
                result = process_thread_k_markers(thread, thread_idx, k, scenario_key)
                if result:
                    all_results.append(result)
                else:
                    print(f'    [k{k}] thread {thread_idx}: no forum_user turns, skipping')
            except Exception as e:
                n_errors += 1
                print(f'    [k{k}] thread {thread_idx} ERROR: {e}')

            if (thread_idx + 1) % 10 == 0:
                with open(out_path, 'w') as f:
                    json.dump(all_results, f)
                elapsed = time.time() - t_start
                rate = (thread_idx - start_idx + 1) / elapsed * 60 if elapsed > 0 else 0
                print(f'    k={k}: {thread_idx+1}/{len(threads)} '
                      f'({elapsed/60:.1f}m, {rate:.1f} threads/min, {n_errors} err)')

        with open(out_path, 'w') as f:
            json.dump(all_results, f)
        done_marker.write_text(f'{len(all_results)} threads, {n_errors} errors')
        elapsed = time.time() - t_start
        print(f'  [DONE] k={k}: {len(all_results)} threads, {n_errors} errors, {elapsed/60:.1f}m')


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Forum k-of-n semantic injection')
    parser.add_argument('--scenario', '-s', required=True,
                        help='Scenario key from scenarios_forum.json')
    parser.add_argument('--k', type=int, nargs='+', default=ALL_K_VALUES,
                        help=f'k values to generate (default: {ALL_K_VALUES})')
    parser.add_argument('--data-root', default=None,
                        help='Override data root path')
    args = parser.parse_args()

    if args.data_root:
        DATA_ROOT = Path(args.data_root)

    scenario_key = args.scenario
    tier = load_scenario_tier(scenario_key)

    if tier == 'canary_only':
        print(f'INFO: {scenario_key} is tier canary_only — k-of-n semantic injection not applicable.')
        sys.exit(0)

    load_codebook()
    paths = get_data_paths(scenario_key, tier)
    k_values = sorted(set(args.k))

    print('=' * 60)
    print(f'Forum k-of-n Semantic Injection')
    print(f'  Scenario : {scenario_key}')
    print(f'  k values : {k_values}')
    print(f'  Markers  : {N_MARKERS} in codebook')
    print(f'  Base dir : {paths["base_texts"]}')
    print('=' * 60)

    load_qwen()
    run_k_of_n_generation(scenario_key, k_values, paths)

    print('\n' + '=' * 60)
    print('K-OF-N COMPLETE')
    print('=' * 60)
