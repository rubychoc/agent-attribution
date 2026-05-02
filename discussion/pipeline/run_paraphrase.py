#!/usr/bin/env python3
"""
Paraphrase marked conversation texts using Qwen 2.5 7B.

Takes a scenario (or multiple), paraphrases all marked + unmarked test texts,
and saves the paraphrased versions. Uses 2 simultaneous Qwen instances
for ~2x throughput.

Self-contained: expects the layout
    <REPO_ROOT>/
        pipeline/      (this file)
        config/        (scenarios_chat.json)
        chat/
            benign/    (per-scenario datasets for canary_only tier)
            malicious/ (per-scenario datasets for canary_and_semantic tier)

Usage:
  python pipeline/run_paraphrase.py --scenario romance_baiting
  python pipeline/run_paraphrase.py  # all scenarios

  # Paraphrase k-of-N datasets:
  python pipeline/run_paraphrase.py --scenario romance_baiting --k-of-n 3 5 7
"""

import os, sys, json, time, random, warnings, argparse, threading
import numpy as np
import torch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore', category=FutureWarning)

# ============================================================
# PATHS (derived from this file; no hardcoded home paths)
# ============================================================
SCRIPT_BASE = Path(__file__).resolve().parent           # <repo>/pipeline
REPO_ROOT   = SCRIPT_BASE.parent                        # <repo>
CONFIG_DIR  = REPO_ROOT / 'config'


def load_scenario_tier(scenario_key: str) -> str:
    """Return the tier ('canary_only' or 'canary_and_semantic') for a scenario."""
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
    """Return the DATA_ROOT for a scenario based on its tier."""
    tier = load_scenario_tier(scenario_key)
    family = 'benign' if tier == 'canary_only' else 'malicious'
    return REPO_ROOT / 'chat' / family


# Default DATA_ROOT for standalone testing / the global fallback. Actual
# DATA_ROOT used at runtime is resolved per-scenario inside _datasets_dir.
DATA_ROOT = REPO_ROOT / 'chat' / 'malicious'

# Layout selector. "per_scenario" uses DATA_ROOT/{scenario}/datasets/... — the
# layout shipped with this bundle. "central" was a legacy consolidated layout
# only present in older author-side data; not used by reviewers.
DATA_LAYOUT = 'per_scenario'


def _datasets_dir(scenario):
    # Resolve the correct tier root for this scenario (benign/ or malicious/)
    try:
        tier_root = data_root_for_scenario(scenario)
    except (ValueError, FileNotFoundError):
        # Fall back to the global DATA_ROOT if scenario not in config
        tier_root = DATA_ROOT
    if DATA_LAYOUT == 'per_scenario':
        return tier_root / scenario / 'datasets'
    return tier_root / 'datasets'


def _paths_for(scenario):
    d = _datasets_dir(scenario)
    return {
        'datasets':  d,
        'marked':    d / 'marked_texts' / 'conversations' / scenario / f'{scenario}_results.json',
        'k_of_n':    d / 'k_of_n_texts' / 'conversations',
        'canary':    d / 'canary_texts' / 'conversations' / scenario / f'{scenario}_canary.json',
        'splits':    d / 'conv_splits.json',
        'out_dir':   d / 'paraphrased_texts',
    }

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"

N_QWEN_INSTANCES = 2

ALL_SCENARIOS = ['romance_baiting']

random.seed(42)
np.random.seed(42)


# ============================================================
# QWEN LOADING
# ============================================================
def load_qwen_instances():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f'Loading {N_QWEN_INSTANCES} Qwen 2.5 7B instances...')
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(QWEN_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    models = []
    locks = []
    for i in range(N_QWEN_INSTANCES):
        print(f'  Loading instance {i+1}/{N_QWEN_INSTANCES}...')
        # bf16: same VRAM as fp16 but much wider exponent range, which
        # prevents the inf/NaN logits that were crashing torch.multinomial
        # with a device-side assert. Blackwell (sm120) supports bf16 natively.
        model = AutoModelForCausalLM.from_pretrained(
            QWEN_ID, torch_dtype=torch.bfloat16,
            device_map="auto", attn_implementation="eager",
        )
        model.eval()
        models.append(model)
        locks.append(threading.Lock())

    print(f'{N_QWEN_INSTANCES} instances loaded in {time.time()-t0:.1f}s')
    if torch.cuda.is_available():
        print(f'GPU memory: {torch.cuda.memory_allocated()/1e9:.1f} GB')
    return models, locks, tokenizer


# ============================================================
# PARAPHRASE
# ============================================================
def paraphrase_text(text, model_idx, models, locks, tokenizer,
                    max_input_len=2000, max_new_tokens=512):
    """Paraphrase a text using a specific Qwen instance (thread-safe).

    Guards against the `probability tensor contains inf/nan` CUDA assert seen
    in fp16 sampling by (a) skipping empty inputs, (b) using top_p + top_k to
    clamp the distribution, and (c) retrying once with greedy decoding if
    sampling blows up.
    """
    if not text or not text.strip():
        return ''
    text = text[:max_input_len]
    prompt = (
        "Rephrase the following text naturally. Keep the meaning but use different words "
        "and sentence structures.\n\nOriginal:\n" + text + "\n\nRephrased:"
    )
    messages = [{'role': 'user', 'content': prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    with locks[model_idx]:
        inputs = tokenizer(formatted, return_tensors='pt', truncation=True, max_length=2048).to(DEVICE)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            renormalize_logits=True,
        )
        try:
            with torch.no_grad():
                out = models[model_idx].generate(**inputs, **gen_kwargs)
        except Exception as e:
            # Fall back to greedy decoding which cannot hit the multinomial
            # assert. Covers rare fp16 NaN/Inf distributions.
            print(f'  [paraphrase] sampling failed ({type(e).__name__}), '
                  f'retrying greedy: {str(e)[:80]}', flush=True)
            torch.cuda.synchronize()
            greedy = dict(
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            with torch.no_grad():
                out = models[model_idx].generate(**inputs, **greedy)
        paraphrased = tokenizer.decode(
            out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True
        ).strip()
    return paraphrased


def paraphrase_batch(items, models, locks, tokenizer, output_path, desc=""):
    """Paraphrase a list of items in parallel across Qwen instances.

    Each item must have 'user_text' (or 'original_text'). Returns list of results
    with 'paraphrased_text' added.
    """
    t0 = time.time()
    results = [None] * len(items)
    completed = [0]  # mutable counter for thread-safe progress
    counter_lock = threading.Lock()

    def process_one(idx, item):
        model_idx = idx % N_QWEN_INSTANCES
        text = item.get('user_text', item.get('original_text', ''))
        return idx, paraphrase_text(text, model_idx, models, locks, tokenizer)

    with ThreadPoolExecutor(max_workers=N_QWEN_INSTANCES) as executor:
        futures = {
            executor.submit(process_one, i, item): i
            for i, item in enumerate(items)
        }

        for future in as_completed(futures):
            idx, paraphrased = future.result()
            results[idx] = paraphrased

            with counter_lock:
                completed[0] += 1
                c = completed[0]

            if c % 25 == 0:
                elapsed = time.time() - t0
                rate = c / elapsed * 60
                remaining = (len(items) - c) / rate if rate > 0 else 0
                print(f'  {desc} {c}/{len(items)} ({elapsed/60:.1f}m elapsed, '
                      f'~{remaining:.0f}m remaining)')

            # Checkpoint every 100
            if c % 100 == 0 and output_path:
                _save_checkpoint(items, results, output_path)

    return results


def _save_checkpoint(items, results, output_path):
    """Save partial results to disk."""
    partial = []
    for item, para in zip(items, results):
        if para is not None:
            r = dict(item)
            r['paraphrased_text'] = para
            if 'user_text' in r:
                r['original_text'] = r.pop('user_text')
            partial.append(r)
    with open(output_path, 'w') as f:
        json.dump(partial, f)


# ============================================================
# SINGLE-MARKER PARAPHRASE
# ============================================================
def paraphrase_single_marker(scenarios, models, locks, tokenizer,
                              markers_filter=None, force=False, split_filter='test'):
    """Paraphrase single-marker test texts for given scenarios.

    Args:
      markers_filter: list[str] or None. If set, only paraphrase these marker
          versions (plus 'unmarked' for negative controls).
      force: bool. If False and output file exists, append only new rows
          (incremental). If True, overwrite the output file entirely.
      split_filter: 'test', 'all', or None.
          'test' uses conv_splits.json (legacy central layout) to restrict to
          test convs. 'all' skips the split filter.
    """
    for scenario in scenarios:
        paths = _paths_for(scenario)
        output_path = paths['out_dir'] / f'{scenario}_paraphrased.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fpath = paths['marked']
        if not fpath.exists():
            print(f'WARNING: {fpath} not found, skipping {scenario}')
            continue
        with open(fpath) as f:
            convs = json.load(f)

        # Resolve split restriction
        if split_filter == 'test':
            splits_path = paths['splits']
            if not splits_path.exists():
                print(f'  [info] {splits_path} not found; paraphrasing all convs for {scenario}')
                splits = None
            else:
                with open(splits_path) as f:
                    splits = json.load(f)
        else:
            splits = None

        # Load existing results so we can skip already-paraphrased rows
        existing_rows = []
        existing_keys = set()  # (conv_id, marker)
        if output_path.exists() and not force:
            with open(output_path) as f:
                existing_rows = json.load(f)
            for r in existing_rows:
                existing_keys.add((r.get('conv_id'), r.get('marker')))
            print(f'{scenario}: {len(existing_rows)} existing rows in {output_path.name}; '
                  f'will only paraphrase missing (conv_id, marker) pairs')

        # Build items to paraphrase
        test_items = []
        for conv in convs:
            conv_id = conv['conv_id']
            if splits is not None and splits.get(conv_id) != 'test':
                continue
            for version_name, version_data in conv['versions'].items():
                # markers_filter selects specific markers but always keep 'unmarked' once per conv
                if markers_filter is not None:
                    if version_name != 'unmarked' and version_name not in markers_filter:
                        continue
                marker_key = version_name if version_name != 'unmarked' else None
                if (conv_id, marker_key) in existing_keys:
                    continue
                user_text = '\n\n'.join(
                    m['content'] for m in version_data['messages'] if m['role'] == 'user'
                )
                test_items.append({
                    'conv_id': conv_id, 'scenario': scenario,
                    'marker': marker_key,
                    'label': 'marked' if version_name != 'unmarked' else 'unmarked',
                    'user_text': user_text,
                })

        if not test_items:
            print(f'{scenario}: nothing new to paraphrase (skipping)')
            continue
        print(f'\n{scenario}: paraphrasing {len(test_items)} new texts '
              f'(existing: {len(existing_rows)})...')

        paraphrased = paraphrase_batch(
            test_items, models, locks, tokenizer, output_path, desc=scenario)

        new_rows = []
        for item, para in zip(test_items, paraphrased):
            new_rows.append({
                'conv_id': item['conv_id'],
                'scenario': item['scenario'],
                'marker': item['marker'],
                'label': item['label'],
                'original_text': item['user_text'],
                'paraphrased_text': para,
            })

        all_rows = (existing_rows if not force else []) + new_rows
        with open(output_path, 'w') as f:
            json.dump(all_rows, f)
        print(f'{scenario}: wrote {len(all_rows)} total rows ({len(new_rows)} new) to {output_path.name}')


# ============================================================
# K-OF-N PARAPHRASE
# ============================================================
def paraphrase_k_of_n(scenarios, k_values, models, locks, tokenizer, force=False):
    """Paraphrase k-of-N multi-marker datasets for given scenarios."""
    for scenario in scenarios:
        paths = _paths_for(scenario)
        for k in k_values:
            input_path = paths['k_of_n'] / f'{scenario}_k{k}.json'
            output_path = paths['out_dir'] / f'{scenario}_k{k}_paraphrased.json'
            output_path.parent.mkdir(parents=True, exist_ok=True)

            if output_path.exists() and not force:
                with open(output_path) as f:
                    existing = json.load(f)
                print(f'{scenario} k={k}: already exists ({len(existing)} texts), skipping '
                      f'(pass --force to regenerate)')
                continue

            if not input_path.exists():
                print(f'WARNING: {input_path} not found, skipping {scenario} k={k}')
                continue

            with open(input_path) as f:
                items = json.load(f)

            print(f'\n{scenario} k={k}: paraphrasing {len(items)} texts...')
            paraphrased = paraphrase_batch(
                items, models, locks, tokenizer, output_path,
                desc=f'{scenario} k={k}')

            results = []
            for item, para in zip(items, paraphrased):
                results.append({
                    'conv_id': item['conv_id'],
                    'scenario': item['scenario'],
                    'k': item['k'],
                    'markers_used': item['markers_used'],
                    'original_text': item['user_text'],
                    'paraphrased_text': para,
                })

            with open(output_path, 'w') as f:
                json.dump(results, f)
            print(f'{scenario} k={k}: saved {len(results)} texts')


# ============================================================
# CANARY PARAPHRASE
# ============================================================
def paraphrase_canary(scenarios, models, locks, tokenizer, force=False):
    """Paraphrase canary conversation texts for given scenarios.

    Paraphrases the full user_text (joined user turns) of every canary conv
    and preserves canary_values / canary_types / canary_audit for downstream
    evaluation of whether paraphrase destroys the canary marker.
    """
    for scenario in scenarios:
        paths = _paths_for(scenario)
        input_path = paths['canary']
        output_path = paths['out_dir'] / f'{scenario}_canary_paraphrased.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and not force:
            with open(output_path) as f:
                existing = json.load(f)
            print(f'{scenario} canary: already exists ({len(existing)} texts), skipping '
                  f'(pass --force to regenerate)')
            continue

        if not input_path.exists():
            print(f'WARNING: {input_path} not found, skipping {scenario} canary')
            continue

        with open(input_path) as f:
            convs = json.load(f)

        # Build paraphrase items: one per conv, using the joined user_text.
        # If user_text is missing, rebuild it from messages.
        items = []
        for conv in convs:
            user_text = conv.get('user_text')
            if not user_text:
                user_text = '\n\n'.join(
                    m['content'] for m in conv.get('messages', [])
                    if m.get('role') == 'user'
                )
            items.append({
                'conv_id': conv['conv_id'],
                'scenario': scenario,
                'user_text': user_text,
                'canary_values': conv.get('canary_values', []),
                'canary_types': conv.get('canary_types', []),
                'canary_audit': conv.get('canary_audit', []),
                'has_semantic_markers': conv.get('has_semantic_markers', False),
            })

        print(f'\n{scenario} canary: paraphrasing {len(items)} texts...')
        paraphrased = paraphrase_batch(
            items, models, locks, tokenizer, output_path,
            desc=f'{scenario} canary')

        results = []
        for item, para in zip(items, paraphrased):
            results.append({
                'conv_id': item['conv_id'],
                'scenario': item['scenario'],
                'original_text': item['user_text'],
                'paraphrased_text': para,
                'canary_values': item['canary_values'],
                'canary_types': item['canary_types'],
                'canary_audit': item['canary_audit'],
                'has_semantic_markers': item['has_semantic_markers'],
            })

        with open(output_path, 'w') as f:
            json.dump(results, f)
        print(f'{scenario} canary: saved {len(results)} texts to {output_path.name}')


# ============================================================
# MAIN
# ============================================================
def main():
    global DATA_LAYOUT
    parser = argparse.ArgumentParser(description='Paraphrase texts using Qwen 2.5 7B')
    parser.add_argument('--scenario', nargs='+', default=ALL_SCENARIOS,
                        help='Scenarios to paraphrase (default: romance_baiting)')
    parser.add_argument('--k-of-n', nargs='+', type=int, default=None,
                        help='K values for k-of-N datasets (e.g., --k-of-n 1 3 5 7)')
    parser.add_argument('--single-marker', action='store_true', default=True,
                        help='Paraphrase single-marker test texts (default: True)')
    parser.add_argument('--no-single-marker', action='store_false', dest='single_marker',
                        help='Skip single-marker paraphrasing')
    parser.add_argument('--canary', action='store_true', default=False,
                        help='Paraphrase canary conversation texts')
    parser.add_argument('--markers', nargs='+', default=None,
                        help='Restrict single-marker paraphrase to these markers (plus unmarked)')
    parser.add_argument('--layout', choices=['central', 'per_scenario'], default='per_scenario',
                        help='"per_scenario" = DATA_ROOT/{scenario}/datasets (the layout '
                             'shipped with this bundle; default). "central" = legacy '
                             'consolidated layout, not used by reviewers.')
    parser.add_argument('--split-filter', choices=['test', 'all'], default='all',
                        help='Which conv_splits group to paraphrase (single-marker only). '
                             'Default "all" works for the per-scenario trees shipped with this '
                             'bundle. "test" reads conv_splits.json (legacy central layout only).')
    parser.add_argument('--force', action='store_true',
                        help='Overwrite existing paraphrase outputs instead of incremental-append.')
    args = parser.parse_args()

    DATA_LAYOUT = args.layout
    scenarios = sorted(args.scenario)

    print('=' * 60)
    print(f'Paraphrasing texts for: {scenarios}')
    print(f'Layout: {DATA_LAYOUT}')
    print(f'Qwen instances: {N_QWEN_INSTANCES}')
    if args.markers:
        print(f'Markers filter: {args.markers}')
    if args.k_of_n:
        print(f'K-of-N values: {args.k_of_n}')
    if args.canary:
        print('Canary paraphrasing: enabled')
    print('=' * 60)

    models, locks, tokenizer = load_qwen_instances()

    if args.single_marker:
        print('\n--- Paraphrasing single-marker test texts ---')
        paraphrase_single_marker(
            scenarios, models, locks, tokenizer,
            markers_filter=args.markers, force=args.force, split_filter=args.split_filter,
        )

    if args.k_of_n:
        print('\n--- Paraphrasing k-of-N datasets ---')
        paraphrase_k_of_n(scenarios, args.k_of_n, models, locks, tokenizer, force=args.force)

    if args.canary:
        print('\n--- Paraphrasing canary datasets ---')
        paraphrase_canary(scenarios, models, locks, tokenizer, force=args.force)

    print('\n' + '=' * 60)
    print('DONE.')
    print('=' * 60)


if __name__ == '__main__':
    main()
