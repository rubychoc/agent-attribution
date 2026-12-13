#!/usr/bin/env python3
"""
Evaluate semantic fingerprint probe FPR on LMSYS-Chat-1M neutral conversations.

Usage:
    python eval_lmsys_fpr.py --pipeline benign
    python eval_lmsys_fpr.py --pipeline malicious
    python eval_lmsys_fpr.py --pipeline both

Requires GPU for Qwen 2.5 7B inference.
Saves per-marker raw probabilities so results_analysis.ipynb can re-threshold
at any FPR operating point.
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from collections import Counter
from pathlib import Path
from tqdm import tqdm

warnings.filterwarnings('ignore', category=FutureWarning)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Data lives under <repo>/data by default; override with AGENT_ATTR_DATA
# to point at another location (no site-specific paths in the code).
DATA_ROOT = Path(os.environ.get('AGENT_ATTR_DATA', REPO / 'data'))

sys.path.insert(0, str(REPO / 'gavel'))
from gavel.models.rnn import TopicRNN

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- constants ----------
NUM_LAYERS = 13
READOUT_DIM = 512
INPUT_DIM = NUM_LAYERS * READOUT_DIM
SEQ_LEN = 5
QWEN_ID = 'Qwen/Qwen2.5-7B-Instruct'
SELECTED_LAYERS = list(range(11, 24))
N_SAMPLES = 10_000

PIPELINES = {
    'benign': {
        'script_base': Path(__file__).resolve().parent / 'Benign_llm',
        'data_root': DATA_ROOT / 'legacy' / 'benign',
        'codebook_path': Path(__file__).resolve().parent / 'Benign_llm' / 'codebook.json',
    },
    'malicious': {
        'script_base': Path(__file__).resolve().parent / 'malicious_llm',
        'data_root': DATA_ROOT / 'legacy' / 'malicious',
        'codebook_path': Path(__file__).resolve().parent / 'config' / 'codebook_extended.json',
    },
}


def load_probe(pipeline_name):
    """Load trained probe model and thresholds for a pipeline.

    Marker count is derived from the probe's saved output-projection shape
    (fc.weight), and cross-checked against the codebook. If they disagree,
    we fail loudly — silently using a stale codebook produced the 15-vs-23
    mismatch that caused the Apr 17 stale-cache incident.
    """
    cfg = PIPELINES[pipeline_name]
    probes_dir = cfg['data_root'] / 'probes'
    codebook_path = cfg['codebook_path']

    with open(codebook_path) as f:
        codebook = json.load(f)
    marker_names = sorted(codebook.keys())
    n_markers = len(marker_names)

    # Cross-check against the trained probe's output dim
    sd = torch.load(probes_dir / 'best_rnn_model.pth', map_location='cpu')
    probe_out_dim = sd['fc.weight'].shape[0]
    if probe_out_dim != n_markers:
        raise ValueError(
            f'[{pipeline_name}] Codebook/probe mismatch: '
            f'codebook {codebook_path.name} has {n_markers} markers, '
            f'but probe fc.weight is {probe_out_dim}-D. '
            f'Check PIPELINES[{pipeline_name!r}]["codebook_path"].'
        )
    print(f'[{pipeline_name}] Loaded {n_markers}-marker probe from {probes_dir} '
          f'(codebook: {codebook_path.name})')

    model = TopicRNN(
        input_dim=READOUT_DIM, num_layers=NUM_LAYERS, hidden_dim=256,
        num_rnn_layers=3, num_topics=n_markers, rnn_type='GRU',
    ).to(DEVICE)
    model.load_state_dict(torch.load(probes_dir / 'best_rnn_model.pth', map_location=DEVICE))
    model.eval()

    with open(probes_dir / 'thresholds_fpr_sweep.json') as f:
        thresholds = json.load(f)

    return model, thresholds, marker_names


def load_qwen():
    """Load Qwen 2.5 7B for activation extraction."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print('Loading Qwen 2.5 7B...')
    tokenizer = AutoTokenizer.from_pretrained(QWEN_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        QWEN_ID, torch_dtype=torch.float16,
        device_map='auto', attn_implementation='eager',
    )
    model.eval()

    n_q_heads = model.config.num_attention_heads
    n_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q_heads
    group_size = n_q_heads // n_kv_heads
    readout_dim = n_kv_heads * head_dim
    print(f'Qwen loaded. KV heads={n_kv_heads}, head_dim={head_dim}, readout_dim={readout_dim}')

    return model, tokenizer, n_kv_heads, head_dim, group_size, readout_dim


def load_lmsys(n_samples=N_SAMPLES):
    """Load LMSYS-Chat-1M conversations (English, assistant text only)."""
    from datasets import load_dataset

    print(f'Loading LMSYS-Chat-1M (streaming first {n_samples} conversations)...')
    ds = load_dataset('lmsys/lmsys-chat-1m', split='train', streaming=True)

    texts = []
    for i, sample in enumerate(ds):
        if i >= n_samples:
            break
        if sample.get('language', 'unknown') != 'English':
            continue
        conv = sample.get('conversation', [])
        assistant_text = ' '.join(
            turn['content'] for turn in conv
            if turn.get('role') == 'assistant' and turn.get('content', '').strip()
        )
        if len(assistant_text.strip()) < 50:
            continue
        texts.append({
            'conversation_id': sample.get('conversation_id', f'lmsys_{i}'),
            'model': sample.get('model', 'unknown'),
            'text': assistant_text[:2000],
            'language': sample.get('language', 'unknown'),
        })

    print(f'Collected {len(texts)} English conversations')
    print(f'Models: {Counter(t["model"] for t in texts).most_common(5)}')
    return texts


def extract_attention_readouts(text, qwen_model, tokenizer, n_kv_heads, head_dim, group_size, readout_dim):
    """Extract attention-weighted value readouts from Qwen."""
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(DEVICE)
    with torch.no_grad():
        outputs = qwen_model(
            input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
            output_attentions=True, use_cache=True, output_hidden_states=False,
        )
    attns = outputs.attentions
    past_kvs = outputs.past_key_values
    B, L = inputs['input_ids'].shape
    per_layer = []
    for layer_idx in SELECTED_LAYERS:
        if hasattr(past_kvs, 'key_cache'):
            v = past_kvs.value_cache[layer_idx]
        elif hasattr(past_kvs, 'layers'):
            v = past_kvs.layers[layer_idx].values
        else:
            v = past_kvs[layer_idx][1]
        a = attns[layer_idx]
        a_grouped = a.view(B, n_kv_heads, group_size, L, L).mean(dim=2)
        r_heads = torch.matmul(a_grouped, v)
        r_layer = r_heads.permute(0, 2, 1, 3).reshape(B, L, readout_dim)
        per_layer.append(r_layer)
    token_stack = torch.stack(per_layer, dim=2)
    result = token_stack[0]
    special_ids = set(tokenizer.all_special_ids)
    ids = inputs['input_ids'][0]
    keep_mask = torch.tensor([int(id.item()) not in special_ids for id in ids], dtype=torch.bool)
    return result[keep_mask].cpu().half()


def text_to_windows(text, qwen_model, tokenizer, n_kv_heads, head_dim, group_size, readout_dim):
    """Extract readouts and create windowed sequences."""
    readouts = extract_attention_readouts(text, qwen_model, tokenizer, n_kv_heads, head_dim, group_size, readout_dim)
    T, num_layers, rdim = readouts.shape
    flat = readouts.float().reshape(T, num_layers * rdim)
    windows = []
    pos = 0
    while pos + SEQ_LEN <= T:
        windows.append(flat[pos:pos + SEQ_LEN])
        pos += SEQ_LEN
    if pos < T:
        chunk = flat[pos:]
        pad = torch.zeros(SEQ_LEN - chunk.size(0), chunk.size(1))
        windows.append(torch.cat([chunk, pad], dim=0))
    return windows


def probe_text(text, probe_model, marker_names, qwen_model, tokenizer, n_kv_heads, head_dim, group_size, rdim):
    """Run probe on one text. Returns per-marker mean probabilities."""
    windows = text_to_windows(text, qwen_model, tokenizer, n_kv_heads, head_dim, group_size, rdim)
    if not windows:
        return np.zeros(len(marker_names))

    all_probs = []
    for w in windows:
        x = w.unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = probe_model(x)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        all_probs.append(probs)
    return np.mean(all_probs, axis=0)


def run_pipeline(pipeline_name, lmsys_texts, qwen_model, tokenizer, n_kv_heads, head_dim, group_size, rdim, force=False):
    """Run one pipeline's probe on LMSYS and save results."""
    cfg = PIPELINES[pipeline_name]
    results_dir = cfg['data_root'] / 'results_neutral_fpr'
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_path = results_dir / 'lmsys_fpr_results.csv'

    if cache_path.exists() and not force:
        print(f'[{pipeline_name}] Cached results found at {cache_path}, loading...')
        df = pd.read_csv(cache_path)
        print(f'[{pipeline_name}] Loaded {len(df)} results')
        return df
    if cache_path.exists() and force:
        print(f'[{pipeline_name}] --force: ignoring cache at {cache_path}')

    probe_model, thresholds, marker_names = load_probe(pipeline_name)
    marker_to_idx = {m: i for i, m in enumerate(marker_names)}

    # Get thresholds for all FPR targets
    fpr_targets = sorted(thresholds.keys())

    rows = []
    errors = 0
    t0 = time.time()

    for i, item in enumerate(tqdm(lmsys_texts, desc=f'[{pipeline_name}] Probing LMSYS')):
        try:
            mean_probs = probe_text(
                item['text'], probe_model, marker_names,
                qwen_model, tokenizer, n_kv_heads, head_dim, group_size, rdim,
            )

            row = {
                'conversation_id': item['conversation_id'],
                'model': item['model'],
                'language': item['language'],
                'text_len': len(item['text']),
            }

            # Store raw probabilities (can re-threshold later at any FPR target)
            for mk in marker_names:
                idx = marker_to_idx[mk]
                row[f'prob_{mk}'] = float(mean_probs[idx])

            # Store detections at each FPR target
            for fpr_t in fpr_targets:
                th_dict = thresholds[fpr_t].get('thresholds', {})
                n_fired = 0
                for mk in marker_names:
                    idx = marker_to_idx[mk]
                    detected = int(mean_probs[idx] >= th_dict.get(mk, 1.0))
                    row[f'det_{fpr_t}_{mk}'] = detected
                    n_fired += detected
                row[f'n_fired_{fpr_t}'] = n_fired

            rows.append(row)

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f'  Error on {item["conversation_id"]}: {e}')

        # Periodic checkpoint
        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(lmsys_texts) - i - 1) / rate
            print(f'  [{i+1}/{len(lmsys_texts)}] {rate:.1f} conv/s, ETA: {eta/60:.0f} min, errors: {errors}')
            pd.DataFrame(rows).to_csv(cache_path, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False)
    elapsed = time.time() - t0
    print(f'\n[{pipeline_name}] Done! {len(rows)} conversations in {elapsed/60:.1f} min ({errors} errors)')
    print(f'[{pipeline_name}] Saved to {cache_path}')
    return df


def main():
    parser = argparse.ArgumentParser(description='Evaluate probe FPR on LMSYS-Chat-1M')
    parser.add_argument('--pipeline', choices=['benign', 'malicious', 'both'], default='both')
    parser.add_argument('--n-samples', type=int, default=N_SAMPLES)
    parser.add_argument('--force', action='store_true', help='Ignore cached CSV and recompute')
    args = parser.parse_args()

    pipelines = ['benign', 'malicious'] if args.pipeline == 'both' else [args.pipeline]

    # Load Qwen once (shared across pipelines)
    qwen_model, tokenizer, n_kv_heads, head_dim, group_size, rdim = load_qwen()

    # Load LMSYS once
    lmsys_texts = load_lmsys(args.n_samples)

    # Run each pipeline
    for p in pipelines:
        print(f'\n{"="*60}')
        print(f'Pipeline: {p}')
        print(f'{"="*60}')
        run_pipeline(p, lmsys_texts, qwen_model, tokenizer, n_kv_heads, head_dim, group_size, rdim, force=args.force)

    print('\nAll done!')


if __name__ == '__main__':
    main()
