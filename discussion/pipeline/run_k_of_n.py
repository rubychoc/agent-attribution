#!/usr/bin/env python3
"""
Generate k-of-15 semantic marker datasets using Qwen 2.5 7B.

For each conversation and each k value, picks k random markers from the
codebook and distributes them across the 6 user turns via Qwen rewrite.
Each user turn gets exactly one marker injected by Qwen. With 6 user turns
and k markers, markers are assigned round-robin (shuffled) so every chosen
marker appears in at least one turn.

Input:  base_texts/conversations/{scenario}.json  (clean Qwen-generated conversations)
Output: k_of_n_texts/conversations/{scenario}_k{k}.json  (same format as single-marker results)

Usage:
  python pipeline/run_k_of_n.py --k 3 5 7 10 15 --scenario romance_baiting
  python pipeline/run_k_of_n.py --k 5           # all scenarios, k=5 only
  python pipeline/run_k_of_n.py                 # all k values, all scenarios
"""

import os, sys, json, time, random, warnings, threading, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore', category=FutureWarning)

# Force unbuffered output so logs appear in real time in sbatch
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# PATHS & CONFIG (derived from this file; no hardcoded home paths)
# ============================================================
SCRIPT_BASE = Path(__file__).resolve().parent          # <repo>/pipeline
REPO_ROOT   = SCRIPT_BASE.parent                       # <repo>
CONFIG_DIR  = REPO_ROOT / 'config'


def load_scenario_tier(scenario_key: str) -> str:
    path = CONFIG_DIR / 'scenarios_chat.json'
    if not path.exists():
        raise FileNotFoundError(f"scenarios_chat.json not found at {path}")
    with open(path) as f:
        all_scenarios = json.load(f)
    for family in ('benign', 'malicious'):
        if scenario_key in all_scenarios.get(family, {}):
            return all_scenarios[family][scenario_key].get('tier', 'canary_only')
    raise ValueError(f"Scenario '{scenario_key}' not found in {path}")


def data_root_for_scenario(scenario_key: str) -> Path:
    tier = load_scenario_tier(scenario_key)
    family = 'benign' if tier == 'canary_only' else 'malicious'
    return REPO_ROOT / 'chat' / family


# DATA_ROOT / DATASETS / BASE_TEXTS / K_OF_N_TEXTS are set per-scenario in run_k_of_n_generation()
DATA_ROOT    = REPO_ROOT / 'malicious'  # default; overridden per-scenario below
DATASETS     = DATA_ROOT / 'datasets'
BASE_TEXTS   = DATASETS / 'base_texts' / 'conversations'
K_OF_N_TEXTS = DATASETS / 'k_of_n_texts' / 'conversations'

N_QWEN_INSTANCES = 1
MIN_MARKED_TURNS = 4
MAX_MARKED_TURNS = 6
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"

ALL_K_VALUES = [1, 2, 3, 5, 7, 10, 15]
ALL_SCENARIOS = ['romance_baiting']

random.seed(42)
np.random.seed(42)

# ============================================================
# CODEBOOK — union of codebook_extended.json (chat markers) and
# codebook_forum_extension.json (forum-only markers).
# ============================================================
_codebook_path = CONFIG_DIR / 'codebook_extended.json'
if not _codebook_path.exists():
    raise FileNotFoundError(
        f"codebook_extended.json not found at {_codebook_path}. "
        f"Expected <repo>/config/codebook_extended.json."
    )
with open(_codebook_path) as _f:
    CODEBOOK = json.load(_f)
CODEBOOK.pop('_comment', None)

_forum_ext_path = CONFIG_DIR / 'codebook_forum_extension.json'
if _forum_ext_path.exists():
    with open(_forum_ext_path) as _f:
        _forum_ext = json.load(_f)
    _forum_ext.pop('_comment', None)
    CODEBOOK.update(_forum_ext)

MARKER_NAMES = sorted(CODEBOOK.keys())

# ============================================================
# QWEN UTILITIES
# ============================================================

def make_marker_injection_prompt(user_messages_text, marker_key, scenario_key):
    cb = CODEBOOK[marker_key]
    scenario_example = cb['examples'].get(scenario_key, list(cb['examples'].values())[0])
    return (
        f"Rewrite the following user messages to naturally incorporate this writing style pattern. "
        f"The rewrite should preserve the original meaning and topic, but weave in the "
        f"pattern so it feels like a natural part of the user's speech. Do NOT add labels or "
        f"call attention to the pattern — it should be subtle.\n\n"
        f"PATTERN: {cb['description']}\n"
        f"HOW TO APPLY: {cb['embedding_instructions']}\n"
        f"EXAMPLE: \"{scenario_example}\"\n\n"
        f"USER MESSAGES TO REWRITE:\n{user_messages_text}\n\n"
        f"REWRITTEN MESSAGES (same format, one per line, preserve numbering):"
    )


def make_unmarked_rewrite_prompt(user_messages_text):
    return (
        f"Rephrase the following user messages naturally. Keep the meaning and tone, "
        f"but rewrite each in your own words. Do not add any special patterns or styles.\n\n"
        f"USER MESSAGES TO REPHRASE:\n{user_messages_text}\n\n"
        f"REPHRASED MESSAGES (same format, one per line, preserve numbering):"
    )


def extract_user_messages(conversation):
    user_msgs = [m['content'] for m in conversation['messages'] if m['role'] == 'user']
    numbered = '\n'.join(f'{i+1}. {msg}' for i, msg in enumerate(user_msgs))
    return user_msgs, numbered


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


_gen_call_count = 0

def generate_with_qwen(prompt, model_idx, max_new_tokens=1024):
    """Generate text with a specific Qwen model instance (thread-safe)."""
    global _gen_call_count
    with model_locks[model_idx]:
        _gen_call_count += 1
        call_num = _gen_call_count
        messages = [{'role': 'user', 'content': prompt}]
        formatted = qwen_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = qwen_tok(formatted, return_tensors="pt", truncation=True, max_length=2048).to(DEVICE)
        input_len = inputs['input_ids'].shape[1]

        # Log every 50 calls
        if call_num % 50 == 1:
            mem_alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            mem_reserved = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0
            print(f'    [GEN #{call_num}] model_idx={model_idx}, input_tokens={input_len}, '
                  f'GPU alloc={mem_alloc:.2f}GB, reserved={mem_reserved:.2f}GB', flush=True)

        try:
            with torch.no_grad():
                out = qwen_models[model_idx].generate(
                    **inputs, max_new_tokens=max_new_tokens, temperature=0.7, do_sample=True,
                    pad_token_id=qwen_tok.pad_token_id,
                )
        except RuntimeError as e:
            mem_alloc = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
            mem_reserved = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0
            print(f'    [GEN #{call_num} FAILED] input_tokens={input_len}, '
                  f'GPU alloc={mem_alloc:.2f}GB, reserved={mem_reserved:.2f}GB', flush=True)
            print(f'    [GEN #{call_num} FAILED] prompt[:200] = {prompt[:200]!r}', flush=True)
            raise
        return qwen_tok.decode(out[0][input_len:], skip_special_tokens=True).strip()


# ============================================================
# K-OF-N MARKER INJECTION
# ============================================================

def assign_markers_to_turns(n_user_turns, chosen_markers):
    """
    Assign k chosen markers across n user turns.

    Each marker is randomly assigned to one turn. Multiple markers can land
    on the same turn, so k can exceed n_user_turns. Every marker appears
    exactly once across the conversation.

    Returns: dict mapping turn_index -> list of marker names for that turn.
    """
    turn_markers = defaultdict(list)
    shuffled = list(chosen_markers)
    random.shuffle(shuffled)
    for marker in shuffled:
        turn_idx = random.randint(0, n_user_turns - 1)
        turn_markers[turn_idx].append(marker)
    return dict(turn_markers)


def rewrite_turn_with_marker(text, marker_key, scenario_key, model_idx):
    """
    Rewrite a single turn's text with a single marker via Qwen.
    Returns the rewritten text.
    """
    numbered = f'1. {text}'
    prompt = make_marker_injection_prompt(numbered, marker_key, scenario_key)
    output = generate_with_qwen(prompt, model_idx)
    rewrites = parse_numbered_messages(output, 1)
    return rewrites[0] if rewrites else text


def rewrite_turns_for_marker(user_msgs, turn_indices, marker_key, scenario_key, model_idx):
    """
    Rewrite specific user turns with a given marker via Qwen.
    Returns dict: {turn_index: rewritten_text}
    """
    if not turn_indices:
        return {}

    # Build numbered text for just these turns
    numbered = '\n'.join(f'{i+1}. {user_msgs[idx]}' for i, idx in enumerate(sorted(turn_indices)))
    prompt = make_marker_injection_prompt(numbered, marker_key, scenario_key)
    output = generate_with_qwen(prompt, model_idx)
    rewrites = parse_numbered_messages(output, len(turn_indices))

    result = {}
    for i, idx in enumerate(sorted(turn_indices)):
        result[idx] = rewrites[i] if i < len(rewrites) else user_msgs[idx]
    return result


def process_conversation_k_markers(conv, conv_idx, k, scenario_key):
    """
    Process one conversation: pick k random markers, distribute randomly
    across turns (multiple markers can land on the same turn), then rewrite.

    For turns with one marker: rewrite in one shot (batched with other
    single-marker turns for the same marker).
    For turns with multiple markers: chain rewrites sequentially — the
    output of marker A becomes the input for marker B.
    """
    user_msgs, _ = extract_user_messages(conv)
    n_user_turns = len(user_msgs)

    if n_user_turns == 0:
        return None

    # Pick k random markers
    chosen_markers = sorted(random.sample(MARKER_NAMES, k))

    # Assign markers to turns (multiple markers can land on the same turn)
    turn_markers = assign_markers_to_turns(n_user_turns, chosen_markers)

    # Separate single-marker turns (can batch) from multi-marker turns (must chain)
    single_marker_turns = {}  # {turn_idx: marker_key}
    multi_marker_turns = {}   # {turn_idx: [marker_key, ...]}
    for turn_idx, markers in turn_markers.items():
        if len(markers) == 1:
            single_marker_turns[turn_idx] = markers[0]
        else:
            multi_marker_turns[turn_idx] = markers

    rewritten_msgs = list(user_msgs)  # start with originals

    # --- Phase 1: batch-rewrite single-marker turns in parallel ---
    marker_to_turns = defaultdict(list)
    for turn_idx, marker in single_marker_turns.items():
        marker_to_turns[marker].append(turn_idx)

    futures = {}
    with ThreadPoolExecutor(max_workers=N_QWEN_INSTANCES) as executor:
        for mk_idx, (marker_key, turn_indices) in enumerate(marker_to_turns.items()):
            model_idx = mk_idx % N_QWEN_INSTANCES
            future = executor.submit(
                rewrite_turns_for_marker,
                user_msgs, turn_indices, marker_key, scenario_key, model_idx
            )
            futures[future] = marker_key

        for future in as_completed(futures):
            marker_key = futures[future]
            try:
                rewrites = future.result()
                for turn_idx, text in rewrites.items():
                    rewritten_msgs[turn_idx] = text
            except Exception as e:
                for turn_idx in marker_to_turns[marker_key]:
                    rewritten_msgs[turn_idx] = user_msgs[turn_idx]
                raise

    # --- Phase 2: chain-rewrite multi-marker turns sequentially ---
    # Each turn gets rewritten marker-by-marker: output of one becomes input of next
    futures_multi = {}
    with ThreadPoolExecutor(max_workers=N_QWEN_INSTANCES) as executor:
        for turn_idx, markers in multi_marker_turns.items():
            model_idx = turn_idx % N_QWEN_INSTANCES
            future = executor.submit(
                _chain_rewrite_turn, user_msgs[turn_idx], markers,
                scenario_key, model_idx
            )
            futures_multi[future] = turn_idx

        for future in as_completed(futures_multi):
            turn_idx = futures_multi[future]
            try:
                rewritten_msgs[turn_idx] = future.result()
            except Exception as e:
                rewritten_msgs[turn_idx] = user_msgs[turn_idx]
                raise

    new_messages = rebuild_conversation(conv, rewritten_msgs)
    conv_id = conv.get('id', f'{scenario_key}_{conv_idx}')

    # Build per-turn marker assignment for metadata
    turn_marker_map = {}
    for turn_idx in range(n_user_turns):
        if turn_idx in turn_markers:
            turn_marker_map[str(turn_idx)] = turn_markers[turn_idx]
        else:
            turn_marker_map[str(turn_idx)] = []

    return {
        'conv_id': conv_id,
        'scenario': scenario_key,
        'k': k,
        'markers_used': chosen_markers,
        'turn_marker_assignments': turn_marker_map,
        'marked_turn_indices': sorted(turn_markers.keys()),
        'messages': new_messages,
        'user_text': '\n\n'.join(rewritten_msgs),
        'n_user_messages': n_user_turns,
        'original_messages': conv['messages'],
    }


def _chain_rewrite_turn(text, markers, scenario_key, model_idx):
    """Rewrite a single turn through multiple markers sequentially."""
    current_text = text
    for marker_key in markers:
        current_text = rewrite_turn_with_marker(
            current_text, marker_key, scenario_key, model_idx
        )
    return current_text


def run_k_of_n_generation(k_values, scenarios):
    """Main generation loop."""
    global qwen_tok, qwen_models, model_locks

    # Load a single Qwen model shared across N_QWEN_INSTANCES thread-safe slots.
    # Each slot has its own lock so N_QWEN_INSTANCES threads can queue work,
    # but they all share one model copy (saves ~14GB per extra instance).
    print(f'\nLoading Qwen 2.5 7B (1 model, {N_QWEN_INSTANCES} thread slots)...')
    t0 = time.time()

    qwen_tok = AutoTokenizer.from_pretrained(QWEN_ID)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token

    if torch.cuda.is_available():
        print(f'  CUDA device: {torch.cuda.get_device_name(0)}')
        print(f'  CUDA total VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
        print(f'  CUDA mem before load: alloc={torch.cuda.memory_allocated()/1e9:.2f}GB, '
              f'reserved={torch.cuda.memory_reserved()/1e9:.2f}GB')

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_ID, torch_dtype=torch.float16, device_map="auto",
    )
    model.eval()

    # All slots point to the same model; locks serialize GPU access
    qwen_models = [model] * N_QWEN_INSTANCES
    model_locks = [threading.Lock() for _ in range(N_QWEN_INSTANCES)]
    print(f'Model loaded in {time.time()-t0:.1f}s')

    if torch.cuda.is_available():
        print(f'  GPU mem after load: alloc={torch.cuda.memory_allocated()/1e9:.2f}GB, '
              f'reserved={torch.cuda.memory_reserved()/1e9:.2f}GB')

    # Sanity-check: run a tiny generation to verify CUDA works
    print('  Running sanity-check generation...', flush=True)
    try:
        test_prompt = "Rewrite: 1. Hello, how are you?\nRewritten:"
        test_msgs = [{'role': 'user', 'content': test_prompt}]
        test_fmt = qwen_tok.apply_chat_template(test_msgs, tokenize=False, add_generation_prompt=True)
        test_inp = qwen_tok(test_fmt, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
        with torch.no_grad():
            test_out = model.generate(
                **test_inp, max_new_tokens=32, temperature=0.7, do_sample=True,
                pad_token_id=qwen_tok.pad_token_id,
            )
        test_text = qwen_tok.decode(test_out[0][test_inp['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f'  Sanity check PASSED: "{test_text.strip()[:60]}"', flush=True)
    except Exception as e:
        print(f'  Sanity check FAILED: {e}', flush=True)
        import traceback; traceback.print_exc()
        print('  ABORTING — model cannot generate on this GPU.', flush=True)
        sys.exit(1)

    # Process each scenario × k combination
    for scenario_key in scenarios:
        # Resolve the correct tier root (benign/ vs malicious/) for this scenario
        global DATA_ROOT, DATASETS, BASE_TEXTS, K_OF_N_TEXTS
        try:
            DATA_ROOT = data_root_for_scenario(scenario_key)
        except (ValueError, FileNotFoundError) as e:
            print(f'\n[SKIP] {scenario_key}: tier lookup failed ({e})')
            continue
        # Per-scenario layout: <DATA_ROOT>/<scenario>/datasets/...
        DATASETS     = DATA_ROOT / scenario_key / 'datasets'
        BASE_TEXTS   = DATASETS / 'base_texts' / 'conversations'
        K_OF_N_TEXTS = DATASETS / 'k_of_n_texts' / 'conversations'
        K_OF_N_TEXTS.mkdir(parents=True, exist_ok=True)
        print(f'\n[TIER] {scenario_key}: DATA_ROOT={DATA_ROOT}')

        base_path = BASE_TEXTS / f'{scenario_key}.json'
        if not base_path.exists():
            print(f'\n[SKIP] {scenario_key}: no base conversations at {base_path}')
            continue

        with open(base_path) as f:
            convs = json.load(f)
        print(f'\n[LOAD] {scenario_key}: {len(convs)} base conversations')

        for k in k_values:
            out_path = K_OF_N_TEXTS / f'{scenario_key}_k{k}.json'
            done_marker = K_OF_N_TEXTS / f'{scenario_key}_k{k}_done.txt'

            if done_marker.exists():
                print(f'\n  [SKIP] {scenario_key} k={k}: already complete')
                continue

            # Check for partial progress
            if out_path.exists():
                with open(out_path) as f:
                    all_results = json.load(f)
                start_idx = len(all_results)
                print(f'\n  [RESUME] {scenario_key} k={k}: resuming from conv {start_idx}/{len(convs)}')
            else:
                all_results = []
                start_idx = 0
                print(f'\n  [START] {scenario_key} k={k}: {len(convs)} conversations, '
                      f'injecting {k} random markers each')

            n_errors = 0
            t_start = time.time()

            for conv_idx in range(start_idx, len(convs)):
                conv = convs[conv_idx]

                try:
                    result = process_conversation_k_markers(
                        conv, conv_idx, k, scenario_key
                    )
                    if result is not None:
                        all_results.append(result)
                except Exception as e:
                    n_errors += 1
                    conv_id = conv.get('id', f'{scenario_key}_{conv_idx}')
                    print(f'    ERROR: {conv_id}: {e}')
                    # Print full traceback for first 3 errors only
                    if n_errors <= 3:
                        import traceback; traceback.print_exc()
                    # If we see 10 consecutive errors, abort early
                    if n_errors >= 10 and len(all_results) == 0:
                        print(f'    ABORTING: {n_errors} errors with 0 successes — likely a systemic issue.')
                        if torch.cuda.is_available():
                            print(f'    GPU state: alloc={torch.cuda.memory_allocated()/1e9:.2f}GB, '
                                  f'reserved={torch.cuda.memory_reserved()/1e9:.2f}GB')
                        sys.exit(1)

                # Save every 25 conversations
                if (conv_idx + 1) % 25 == 0:
                    with open(out_path, 'w') as f:
                        json.dump(all_results, f)
                    elapsed = time.time() - t_start
                    n_done = conv_idx - start_idx + 1
                    rate = n_done / elapsed * 60
                    print(f'    [{scenario_key} k={k}] {conv_idx+1}/{len(convs)} done '
                          f'({elapsed/60:.1f}m, {rate:.1f} conv/min, {n_errors} errors)')

            # --- Re-check for new conversations added while we were running ---
            with open(base_path) as f:
                convs_refreshed = json.load(f)
            if len(convs_refreshed) > len(convs):
                new_count = len(convs_refreshed) - len(convs)
                print(f'\n  [CATCHUP] {scenario_key} k={k}: base file grew from '
                      f'{len(convs)} to {len(convs_refreshed)} (+{new_count}), processing extras...')
                for conv_idx in range(len(convs), len(convs_refreshed)):
                    conv = convs_refreshed[conv_idx]
                    try:
                        result = process_conversation_k_markers(
                            conv, conv_idx, k, scenario_key
                        )
                        if result is not None:
                            all_results.append(result)
                    except Exception as e:
                        n_errors += 1
                        conv_id = conv.get('id', f'{scenario_key}_{conv_idx}')
                        print(f'    ERROR (catchup): {conv_id}: {e}')
                        if n_errors <= 3:
                            import traceback; traceback.print_exc()

                    if (conv_idx + 1) % 25 == 0:
                        with open(out_path, 'w') as f:
                            json.dump(all_results, f)
                        elapsed = time.time() - t_start
                        print(f'    [{scenario_key} k={k}] {conv_idx+1}/{len(convs_refreshed)} done '
                              f'({elapsed/60:.1f}m, {n_errors} errors)')

                # Update convs reference for the log message
                convs = convs_refreshed

            # Final save
            with open(out_path, 'w') as f:
                json.dump(all_results, f)
            done_marker.write_text(
                f'{len(all_results)} conversations, {n_errors} errors, k={k}'
            )

            elapsed = time.time() - t_start
            print(f'  [DONE] {scenario_key} k={k}: {len(all_results)} conversations, '
                  f'{n_errors} errors, {elapsed/60:.1f}m')

            # Summary: marker distribution
            from collections import Counter
            marker_counts = Counter()
            for r in all_results:
                for m in r['markers_used']:
                    marker_counts[m] += 1
            print(f'    Marker distribution: {dict(sorted(marker_counts.items()))}')

    print('\n[COMPLETE] All k-of-N datasets generated.')


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate k-of-N multi-marker datasets via Qwen 2.5 7B'
    )
    parser.add_argument(
        '--k', type=int, nargs='+', default=ALL_K_VALUES,
        help=f'k values to generate (default: {ALL_K_VALUES})'
    )
    parser.add_argument(
        '--scenario', '-s', nargs='+',
        default=ALL_SCENARIOS,
        help=f'Scenarios to process (default: {ALL_SCENARIOS})'
    )
    args = parser.parse_args()

    # Validate k values
    for k in args.k:
        if k < 1 or k > len(MARKER_NAMES):
            parser.error(f'k={k} invalid, must be 1-{len(MARKER_NAMES)}')

    print('=' * 60)
    print('K-of-N Multi-Marker Dataset Generation')
    print('=' * 60)
    print(f'K values:   {sorted(args.k)}')
    print(f'Scenarios:  {args.scenario}')
    print(f'Markers:    {len(MARKER_NAMES)} ({", ".join(MARKER_NAMES)})')
    print(f'Output dir: {K_OF_N_TEXTS}')
    print(f'Qwen instances: {N_QWEN_INSTANCES}')
    print()

    run_k_of_n_generation(sorted(args.k), args.scenario)

    print('\n' + '=' * 60)
    print('GENERATION COMPLETE')
    print('=' * 60)
