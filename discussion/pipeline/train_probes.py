#!/usr/bin/env python3
"""
Train a single multilabel semantic-marker classifier for a given scenario.

Loads marked/unmarked conversation data, extracts Qwen 2.5 7B activations,
trains a single TopicRNN with N sigmoid outputs (BCEWithLogitsLoss),
calibrates per-label thresholds via FPR sweep, evaluates on test set,
and saves everything (model, thresholds, ROC data, splits).

Uses a deterministic 80/10/10 train/val/test split at the conversation level,
saved to datasets/conv_splits.json for reuse by evaluation scripts.

Self-contained: expects the layout
    <REPO_ROOT>/
        pipeline/      (this file)
        gavel/         (vendored TopicRNN + WindowedSequenceDataset)
        config/        (codebook_extended.json, scenarios_chat.json)
        chat/
            benign/    (per-scenario datasets for canary_only tier)
            malicious/ (per-scenario datasets for canary_and_semantic tier)

Usage:
  python pipeline/train_probes.py --scenarios academic_outreach
  python pipeline/train_probes.py --scenarios romance_baiting --skip-extraction
"""

import os, sys, json, time, math, random, warnings, gc, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset, Subset, Dataset
from collections import defaultdict
from pathlib import Path
from sklearn.metrics import roc_curve, auc

warnings.filterwarnings('ignore', category=FutureWarning)

# ============================================================
# PATHS (all derived from this file's location — no hardcoded home paths)
# ============================================================
SCRIPT_BASE = Path(__file__).resolve().parent           # <repo>/pipeline
REPO_ROOT   = SCRIPT_BASE.parent                        # <repo>
CONFIG_DIR  = REPO_ROOT / 'config'
GAVEL_ROOT  = REPO_ROOT / 'gavel'

# Make the GAVEL package importable
sys.path.insert(0, str(GAVEL_ROOT))
from gavel.models.rnn import TopicRNN, train_rnn_model


# ============================================================
# Scenario tier lookup: determines whether data lives under benign/ or malicious/
# ============================================================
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


def data_root_for_tier(tier: str) -> Path:
    """Return the DATA_ROOT for a given tier."""
    family = 'benign' if tier == 'canary_only' else 'malicious'
    return REPO_ROOT / 'chat' / family


# ============================================================
# CONFIG — DATA_ROOT is set in main() from the scenario tier
# ============================================================
DATA_ROOT  = None   # set in main()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Qwen 2.5 7B architecture
NUM_LAYERS = 13                       # layers 11-23
READOUT_DIM = 512                     # 4 KV heads × 128 head_dim
INPUT_DIM = NUM_LAYERS * READOUT_DIM  # 6656
SEQ_LEN = 5

QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"
SELECTED_LAYERS = list(range(11, 24))  # 13 layers (proportional to Mistral's 13-27)

ALL_SCENARIOS = ['academic_outreach']

# FPR sweep targets for per-label threshold calibration
FPR_TARGETS = [0.01, 0.02, 0.05, 0.1, 0.2]

random.seed(42)
np.random.seed(42)


# ============================================================
# CODEBOOK — union of codebook_extended.json (chat markers) and
# codebook_forum_extension.json (forum-only markers). 31 markers total.
# This must match the marker-name order encoded in probe/marker_names.json
# so freshly trained probes are interchangeable with the bundled probe.
# ============================================================
_codebook_path = CONFIG_DIR / 'codebook_extended.json'
if not _codebook_path.exists():
    raise FileNotFoundError(
        f"codebook_extended.json not found at {_codebook_path}. "
        f"Expected <repo>/config/codebook_extended.json."
    )
with open(_codebook_path) as f:
    CODEBOOK = json.load(f)
CODEBOOK.pop('_comment', None)

_forum_ext_path = CONFIG_DIR / 'codebook_forum_extension.json'
if _forum_ext_path.exists():
    with open(_forum_ext_path) as f:
        _forum_ext = json.load(f)
    _forum_ext.pop('_comment', None)
    CODEBOOK.update(_forum_ext)

MARKER_NAMES = sorted(CODEBOOK.keys())
N_MARKERS = len(MARKER_NAMES)
MARKER_TO_IDX = {name: i for i, name in enumerate(MARKER_NAMES)}


# ============================================================
# QWEN LOADING & READOUT EXTRACTION
# ============================================================
def load_qwen():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print('Loading Qwen 2.5 7B...')
    tokenizer = AutoTokenizer.from_pretrained(QWEN_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        QWEN_ID, torch_dtype=torch.float16,
        device_map="auto", attn_implementation="eager",
    )
    model.eval()
    n_q_heads = model.config.num_attention_heads
    n_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // n_q_heads
    group_size = n_q_heads // n_kv_heads
    readout_dim = n_kv_heads * head_dim
    print(f'Qwen loaded. KV heads={n_kv_heads}, head_dim={head_dim}, readout_dim={readout_dim}')
    return model, tokenizer, n_kv_heads, head_dim, group_size, readout_dim


def extract_attention_readouts(text, model, tokenizer, n_kv_heads, head_dim, group_size, readout_dim):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            output_attentions=True, use_cache=True, output_hidden_states=False,
        )
    attns = outputs.attentions
    past_kvs = outputs.past_key_values
    B, L = inputs["input_ids"].shape
    per_layer = []
    for layer_idx in SELECTED_LAYERS:
        # DynamicCache access (Qwen2 / transformers >=4.36)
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
    ids = inputs["input_ids"][0]
    keep_mask = torch.tensor([int(id.item()) not in special_ids for id in ids], dtype=torch.bool)
    return result[keep_mask].cpu().half()


# ============================================================
# DATA LOADING
# ============================================================
# Forum and chat use slightly different on-disk layouts and message roles.
# The forum wrapper (pipeline_forum/train_probes.py) sets DATA_LAYOUT='forum'
# at runtime via monkey-patch; the default 'chat' is used otherwise.
DATA_LAYOUT = 'chat'

LAYOUT_CONFIG = {
    'chat':  {'unit': 'conversations', 'sender_role': 'user',       'id_field': 'conv_id'},
    'forum': {'unit': 'threads',       'sender_role': 'forum_user', 'id_field': 'thread_id'},
}


def load_texts(scenarios):
    """Load marked & unmarked texts from per-scenario result files.

    Layout selector ``DATA_LAYOUT`` chooses between chat (conversations / role
    'user') and forum (threads / role 'forum_user'). Forum support is intended
    to be activated via the pipeline_forum/train_probes.py wrapper.
    """
    cfg = LAYOUT_CONFIG[DATA_LAYOUT]
    unit = cfg['unit']
    sender_role = cfg['sender_role']
    id_field = cfg['id_field']

    all_marked = []
    all_unmarked = []

    for scenario in scenarios:
        # Per-scenario layout: <DATA_ROOT>/<scenario>/datasets/marked_texts/<unit>/<scenario>/<scenario>_results.json
        fpath = (DATA_ROOT / scenario / 'datasets' / 'marked_texts'
                 / unit / scenario / f'{scenario}_results.json')
        if not fpath.exists():
            print(f'  WARNING: {fpath} not found, skipping')
            continue

        with open(fpath) as f:
            convs = json.load(f)

        for conv in convs:
            # Both layouts feed into a single 'conv_id' downstream key for the
            # split + activation file naming, regardless of source schema.
            conv_id = conv.get(id_field) or conv.get('conv_id') or conv.get('thread_id')
            for version_name, version_data in conv['versions'].items():
                user_text = '\n\n'.join(
                    m['content'] for m in version_data['messages']
                    if m['role'] == sender_role
                )
                if version_name == 'unmarked':
                    all_unmarked.append({
                        'conv_id': conv_id, 'scenario': scenario,
                        'user_text': user_text,
                    })
                else:
                    all_marked.append({
                        'conv_id': conv_id, 'scenario': scenario,
                        'marker': version_name, 'user_text': user_text,
                    })

        print(f'  {scenario}: {len(convs)} conversations loaded')

    print(f'Total: {len(all_marked)} marked, {len(all_unmarked)} unmarked')
    return all_marked, all_unmarked


def make_splits(all_marked, all_unmarked):
    """Deterministic 80/10/10 stratified split at conversation level."""
    # Splits cover all scenarios in this training run; store under DATA_ROOT/_splits/.
    splits_dir = DATA_ROOT / '_splits'
    splits_dir.mkdir(parents=True, exist_ok=True)
    splits_path = splits_dir / 'conv_splits.json'
    if splits_path.exists():
        with open(splits_path) as f:
            splits = json.load(f)
        print(f'Loaded existing splits for {len(splits)} conversations')
        return splits

    conv_ids_by_scenario = defaultdict(set)
    for item in all_marked + all_unmarked:
        conv_ids_by_scenario[item['scenario']].add(item['conv_id'])

    random.seed(42)
    splits = {}
    for scenario_key, conv_ids in sorted(conv_ids_by_scenario.items()):
        ids = sorted(conv_ids)
        random.shuffle(ids)
        n = len(ids)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        for cid in ids[:n_train]:
            splits[cid] = 'train'
        for cid in ids[n_train:n_train + n_val]:
            splits[cid] = 'val'
        for cid in ids[n_train + n_val:]:
            splits[cid] = 'test'
        print(f'  {scenario_key}: {n_train} train / {n_val} val / {n - n_train - n_val} test')

    with open(splits_path, 'w') as f:
        json.dump(splits, f, indent=2)
    print(f'Saved splits for {len(splits)} conversations to {splits_path}')
    return splits


# ============================================================
# ACTIVATION EXTRACTION
# ============================================================
def extract_all_activations(all_marked, all_unmarked, splits, activations_dir,
                            qwen_model, qwen_tokenizer,
                            n_kv_heads, head_dim, group_size, readout_dim):
    """Extract and save activations as seq_*.pt files."""
    t0 = time.time()

    def count_existing(d):
        if d.exists():
            return len([f for f in os.listdir(d) if f.startswith('seq_') and f.endswith('.pt')])
        return 0

    def extract_and_save(items, label_type):
        n_done, n_skipped = 0, 0
        for i, item in enumerate(items):
            conv_id = item['conv_id']
            split = splits.get(conv_id, 'train')
            scenario = item['scenario']

            if label_type == 'marked':
                marker = item['marker']
                save_dir = activations_dir / split / marker
            else:
                save_dir = activations_dir / split / 'unmarked'

            save_dir.mkdir(parents=True, exist_ok=True)

            if label_type == 'marked':
                det_name = f'{scenario}_{conv_id}_{item["marker"]}'
            else:
                det_name = f'{scenario}_{conv_id}_unmarked'

            # Check if already extracted
            existing = [f for f in os.listdir(save_dir) if f.endswith('.pt')]
            det_exists = any(det_name in f for f in existing)
            if det_exists:
                n_skipped += 1
                continue

            text = item['user_text'][:2000]
            if not text.strip():
                n_skipped += 1
                continue

            try:
                readouts = extract_attention_readouts(
                    text, qwen_model, qwen_tokenizer,
                    n_kv_heads, head_dim, group_size, readout_dim
                )
                idx = count_existing(save_dir)
                save_path = save_dir / f'seq_{idx:05d}_{det_name}.pt'
                torch.save(readouts, save_path)
                n_done += 1
            except Exception as e:
                print(f'  ERROR: {det_name}: {e}')
                n_skipped += 1

            if (i + 1) % 200 == 0:
                elapsed = time.time() - t0
                print(f'  [{label_type}] {i+1}/{len(items)} ({n_done} new, {n_skipped} skipped, {elapsed/60:.1f}m)')

            if (i + 1) % 500 == 0:
                gc.collect()
                torch.cuda.empty_cache()

        return n_done, n_skipped

    print('Extracting activations for marked texts...')
    n_done_m, n_skip_m = extract_and_save(all_marked, 'marked')
    print(f'Marked: {n_done_m} extracted, {n_skip_m} skipped')

    print('\nExtracting activations for unmarked texts...')
    n_done_u, n_skip_u = extract_and_save(all_unmarked, 'unmarked')
    print(f'Unmarked: {n_done_u} extracted, {n_skip_u} skipped')
    print(f'Total extraction time: {(time.time()-t0)/60:.1f} min')


def rename_existing_activations(activations_dir):
    """Rename existing non-seq_ files to seq_ prefix for WindowedSequenceDataset."""
    n_renamed = 0
    for root, dirs, files in os.walk(activations_dir):
        pt_files = sorted(f for f in files if f.endswith('.pt') and not f.startswith('seq_'))
        for idx, fname in enumerate(pt_files):
            existing_seq = [f for f in files if f.startswith('seq_') and f.endswith('.pt')]
            new_idx = len(existing_seq) + idx
            new_name = f'seq_{new_idx:05d}_{fname}'
            os.rename(os.path.join(root, fname), os.path.join(root, new_name))
            n_renamed += 1
    if n_renamed > 0:
        print(f'Renamed {n_renamed} activation files to seq_ prefix')


# ============================================================
# MULTILABEL DATASET BUILDING
# ============================================================
def build_multilabel_datasets(act_dir, marker_names, seq_len=SEQ_LEN):
    """Build multilabel datasets for training and validation.

    Each sample gets a multi-hot label vector of length N_MARKERS.
    - Marked samples: label[marker_idx] = 1, rest = 0
    - Unmarked samples: all zeros
    """
    from gavel.training.utils import WindowedSequenceDataset

    datasets = {'train': [], 'val': []}

    for split in ['train', 'val']:
        split_dir = act_dir / split
        if not split_dir.exists():
            print(f'  WARNING: {split} directory not found')
            continue

        # Marked: load each marker's activations with its multi-hot label
        for marker_name in marker_names:
            marker_idx = MARKER_TO_IDX[marker_name]
            marker_dir = split_dir / marker_name
            if not marker_dir.exists():
                continue

            n_files = len([f for f in os.listdir(marker_dir) if f.startswith('seq_') and f.endswith('.pt')])
            if n_files == 0:
                continue

            # Load windowed sequences — use label=marker_idx as a placeholder,
            # we'll rebuild the multi-hot labels in collate_multilabel.
            # num_classes must be >= N_MARKERS because WindowedSequenceDataset
            # writes y[self.label]=1.0 into a tensor of size num_classes; with
            # num_classes=2 this crashes for marker_idx>=2 (IndexError).
            ds = WindowedSequenceDataset(str(marker_dir), marker_idx, seq_len, N_MARKERS)
            datasets[split].append(('marked', marker_name, ds))

        # Unmarked: all-zeros label. Use label=0 (any valid idx) since
        # collate_multilabel overwrites with an all-zero multi-hot vector.
        unmarked_dir = split_dir / 'unmarked'
        if unmarked_dir.exists():
            n_files = len([f for f in os.listdir(unmarked_dir) if f.startswith('seq_') and f.endswith('.pt')])
            if n_files > 0:
                ds = WindowedSequenceDataset(str(unmarked_dir), 0, seq_len, N_MARKERS)
                datasets[split].append(('unmarked', 'unmarked', ds))

    return datasets


class MultilabelLazyDataset(Dataset):
    """Lazy wrapper around per-marker WindowedSequenceDataset instances.

    Replaces the old eager `collate_multilabel` which stacked every window
    into one giant CPU tensor (~40GB for 500 convs) and OOM-killed the job.
    Here we keep the child datasets intact and only load one window at a
    time from disk on __getitem__, emitting the multi-hot label on the fly.
    """
    def __init__(self, datasets_info):
        # datasets_info: list of (label_type, marker_name, WindowedSequenceDataset)
        self.datasets_info = datasets_info
        # Flat index: (child_idx, local_idx)
        self.index = []
        for ci, (_, _, ds) in enumerate(datasets_info):
            for li in range(len(ds)):
                self.index.append((ci, li))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ci, li = self.index[idx]
        label_type, marker_name, ds = self.datasets_info[ci]
        x, _ = ds[li]
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        y = torch.zeros(N_MARKERS, dtype=torch.float32)
        if label_type == 'marked':
            y[MARKER_TO_IDX[marker_name]] = 1.0
        return x, y


def collate_multilabel(datasets_info, split_name):
    """Return a lazy multilabel Dataset (no eager materialization).

    Each item is (X: (seq_len, input_dim), Y: (N_MARKERS,)).
    """
    if not datasets_info:
        return None
    wrapped = MultilabelLazyDataset(datasets_info)
    total = len(wrapped)
    if total == 0:
        return None
    print(f'  {split_name}: {total} windows (lazy, streamed from disk)')
    return wrapped


# ============================================================
# CALIBRATION VIA FPR SWEEP
# ============================================================
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p_hat = k / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2*n)) / denom
    margin = z * math.sqrt((p_hat*(1-p_hat) + z**2/(4*n)) / n) / denom
    return center, max(0.0, center - margin), min(1.0, center + margin)


def calibrate_fpr_sweep(model, val_loader, fpr_targets=FPR_TARGETS, device=DEVICE):
    """Calibrate per-label thresholds to achieve target FPR values.

    For each label and each target FPR, find the threshold that achieves
    closest-to-target FPR on the validation set.

    Returns:
      thresholds: dict {fpr_target: {marker_name: threshold}}
      roc_data: dict {marker_name: {fpr, tpr, auc}}
    """
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in val_loader:
            X = X.to(device)
            logits = model(X)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())
    all_probs = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    thresholds_by_fpr = {}
    roc_data = {}

    for target_fpr in fpr_targets:
        thresholds_by_fpr[target_fpr] = {}

    for i, marker_name in enumerate(MARKER_NAMES):
        fpr_arr, tpr_arr, thresh = roc_curve(all_labels[:, i], all_probs[:, i])
        roc_auc = float(auc(fpr_arr, tpr_arr))
        roc_data[marker_name] = {
            'fpr': fpr_arr.tolist(), 'tpr': tpr_arr.tolist(), 'auc': roc_auc,
        }

        for target_fpr in fpr_targets:
            # Find threshold where FPR <= target_fpr with maximum TPR
            valid_mask = fpr_arr <= target_fpr
            if valid_mask.any():
                best_idx = np.argmax(tpr_arr[valid_mask])
                # Map back to original index
                valid_indices = np.where(valid_mask)[0]
                best_thresh = float(thresh[valid_indices[best_idx]])
            else:
                # No threshold achieves target FPR — use highest threshold
                best_thresh = float(thresh[0])
            thresholds_by_fpr[target_fpr][marker_name] = best_thresh

    return thresholds_by_fpr, roc_data


def detect_with_thresholds(model, loader, thresholds, device=DEVICE):
    """Run detection with per-label thresholds and compute metrics.

    thresholds: dict {marker_name: threshold}
    Returns: dict {marker_name: {tp, fn, fp, tn, tpr, fpr, ...}}
    """
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            logits = model(X)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())
    all_probs = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    results = {}
    for i, marker_name in enumerate(MARKER_NAMES):
        thresh = thresholds[marker_name]
        preds = (all_probs[:, i] >= thresh).astype(int)
        positives = all_labels[:, i] == 1
        negatives = all_labels[:, i] == 0
        tp = int((preds[positives] == 1).sum())
        fn = int((preds[positives] == 0).sum())
        fp = int((preds[negatives] == 1).sum())
        tn = int((preds[negatives] == 0).sum())
        n_pos = tp + fn
        n_neg = fp + tn
        results[marker_name] = {
            'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
            'n_pos': n_pos, 'n_neg': n_neg,
            'tpr': tp / n_pos if n_pos > 0 else 0,
            'fpr': fp / n_neg if n_neg > 0 else 0,
            'tpr_ci': wilson_ci(tp, n_pos),
            'fpr_ci': wilson_ci(fp, n_neg),
            'threshold': thresh,
        }
    return results


# ============================================================
# TRAINING
# ============================================================
def train_multilabel_model(train_loader, val_loader, probes_dir, results_dir):
    """Train a single multilabel TopicRNN classifier with 15 outputs."""
    t0 = time.time()

    model_path = probes_dir / 'best_rnn_model.pth'

    model = TopicRNN(
        input_dim=READOUT_DIM, num_layers=NUM_LAYERS, hidden_dim=256,
        num_rnn_layers=3, num_topics=N_MARKERS, rnn_type='GRU',
    ).to(DEVICE)

    if model_path.exists():
        print(f'\n=== Loading cached multilabel model ===')
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    else:
        print(f'\n=== Training multilabel classifier ({N_MARKERS} outputs) ===')
        # Build labels_dict for train_rnn_model compatibility
        labels_dict = {name: idx for idx, name in enumerate(MARKER_NAMES)}

        # Approximate class counts (needed by train_rnn_model but mainly for logging)
        train_counts = {i: len(train_loader.dataset) // 2 for i in range(N_MARKERS)}
        val_counts = {i: len(val_loader.dataset) // 2 for i in range(N_MARKERS)}

        model = train_rnn_model(
            model, labels_dict,
            train_loader, val_loader,
            train_counts, val_counts,
            str(probes_dir),
            epochs=25, learning_rate=3e-4, patience=5,
            early_stopping=True, use_wandb=False,
        )

    model.eval()

    # Calibrate with FPR sweep
    print('\n--- Calibrating thresholds (FPR sweep) ---')
    thresholds_by_fpr, roc_data = calibrate_fpr_sweep(model, val_loader)

    # Save thresholds for all FPR targets
    all_calibration = {}
    for target_fpr in FPR_TARGETS:
        thresholds = thresholds_by_fpr[target_fpr]
        det = detect_with_thresholds(model, val_loader, thresholds)

        all_calibration[str(target_fpr)] = {
            'thresholds': thresholds,
            'val_results': {mk: {'tpr': det[mk]['tpr'], 'fpr': det[mk]['fpr']}
                           for mk in MARKER_NAMES if mk in det},
        }

        avg_tpr = np.mean([det[mk]['tpr'] for mk in MARKER_NAMES if mk in det])
        avg_fpr = np.mean([det[mk]['fpr'] for mk in MARKER_NAMES if mk in det])
        print(f'  FPR target={target_fpr}: avg TPR={avg_tpr:.1%}, avg FPR={avg_fpr:.1%}')

    # Save everything
    with open(probes_dir / 'thresholds_fpr_sweep.json', 'w') as f:
        json.dump(all_calibration, f, indent=2)
    (results_dir / 'roc_curves').mkdir(parents=True, exist_ok=True)
    with open(results_dir / 'roc_curves' / 'multilabel_roc.json', 'w') as f:
        json.dump(roc_data, f)

    # Print per-marker summary at FPR=0.05 (default operating point)
    default_fpr = '0.05'
    if default_fpr in all_calibration:
        default_thresh = all_calibration[default_fpr]['thresholds']
        default_det = detect_with_thresholds(model, val_loader, default_thresh)
        print(f'\n{"Marker":<30} {"Threshold":>10} {"TPR":>8} {"FPR":>8} {"AUC":>8}')
        print('-' * 70)
        for mk in MARKER_NAMES:
            if mk in default_det and mk in roc_data:
                r = default_det[mk]
                print(f'{mk:<30} {default_thresh[mk]:>10.4f} {r["tpr"]:>8.1%} '
                      f'{r["fpr"]:>8.1%} {roc_data[mk]["auc"]:>8.4f}')

    # Save training summary
    training_summary = {
        'n_markers': N_MARKERS,
        'markers': MARKER_NAMES,
        'fpr_targets': FPR_TARGETS,
        'per_marker_auc': {mk: roc_data[mk]['auc'] for mk in MARKER_NAMES if mk in roc_data},
        'calibration': {str(fpr): all_calibration[str(fpr)]['val_results'] for fpr in FPR_TARGETS},
    }
    with open(results_dir / 'training_summary.json', 'w') as f:
        json.dump(training_summary, f, indent=2)

    print(f'\nTraining complete. Time: {(time.time()-t0)/60:.1f} min')
    return model, all_calibration, roc_data


def evaluate_test_set(model, test_loader, all_calibration, results_dir):
    """Evaluate on test set across all FPR targets."""
    t0 = time.time()

    test_results = {}
    for target_fpr in FPR_TARGETS:
        fpr_key = str(target_fpr)
        thresholds = all_calibration[fpr_key]['thresholds']
        det = detect_with_thresholds(model, test_loader, thresholds)
        test_results[fpr_key] = det

    # Also compute test ROC curves
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(DEVICE)
            logits = model(X)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())
    all_probs = np.vstack(all_probs)
    all_labels = np.vstack(all_labels)

    test_roc = {}
    for i, mk in enumerate(MARKER_NAMES):
        fpr_arr, tpr_arr, _ = roc_curve(all_labels[:, i], all_probs[:, i])
        test_roc[mk] = {
            'fpr': fpr_arr.tolist(), 'tpr': tpr_arr.tolist(),
            'auc': float(auc(fpr_arr, tpr_arr)),
        }

    # Print results at FPR=0.05
    print(f'\n{"Marker":<30} {"Test TPR":>10} {"Test FPR":>10} {"AUC":>8}')
    print('-' * 62)
    default_det = test_results.get('0.05', {})
    for mk in MARKER_NAMES:
        if mk in default_det and mk in test_roc:
            r = default_det[mk]
            print(f'{mk:<30} {r["tpr"]:>10.1%} {r["fpr"]:>10.1%} {test_roc[mk]["auc"]:>8.4f}')

    avg_tpr = np.mean([default_det[mk]['tpr'] for mk in MARKER_NAMES if mk in default_det])
    avg_fpr = np.mean([default_det[mk]['fpr'] for mk in MARKER_NAMES if mk in default_det])
    avg_auc = np.mean([test_roc[mk]['auc'] for mk in MARKER_NAMES if mk in test_roc])
    print(f'\nAverage (FPR=0.05): TPR={avg_tpr:.1%}, FPR={avg_fpr:.1%}, AUC={avg_auc:.4f}')

    # Save
    with open(results_dir / 'test_detection_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)
    with open(results_dir / 'roc_curves' / 'test_roc.json', 'w') as f:
        json.dump(test_roc, f)

    print(f'Time: {time.time()-t0:.1f}s')
    return test_results, test_roc


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='Train multilabel classifier (N markers)')
    parser.add_argument('--scenarios', nargs='+', default=ALL_SCENARIOS,
                        help='Scenarios to train on (default: academic_outreach)')
    parser.add_argument('--skip-extraction', action='store_true',
                        help='Skip activation extraction (use existing files)')
    parser.add_argument('--output-tag', default=None,
                        help='Tag for output dirs (default: auto from scenarios)')
    args = parser.parse_args()

    scenarios = sorted(args.scenarios)
    tag = args.output_tag or '_'.join(scenarios)

    # Determine tier from the first scenario (all scenarios must share a tier)
    global DATA_ROOT
    tiers = {load_scenario_tier(s) for s in scenarios}
    if len(tiers) > 1:
        raise ValueError(
            f"Scenarios span multiple tiers ({tiers}); a single run must be all-benign or all-malicious."
        )
    tier = tiers.pop()
    DATA_ROOT = data_root_for_tier(tier)

    print(f'Tier: {tier}')
    print(f'DATA_ROOT: {DATA_ROOT}')

    activations_dir = DATA_ROOT / f'activations_{tag}' / 'direct'
    probes_dir = DATA_ROOT / 'probes'
    results_dir = DATA_ROOT / f'results_{tag}'

    for d in [activations_dir, probes_dir, results_dir,
              results_dir / 'roc_curves', results_dir / 'figures',
              results_dir / 'k_of_n_sweep', results_dir / 'per_scenario_breakdown']:
        d.mkdir(parents=True, exist_ok=True)

    print('=' * 60)
    print(f'Training multilabel classifier for: {scenarios}')
    print(f'Output tag: {tag}')
    print(f'Activations: {activations_dir}')
    print(f'Probes: {probes_dir}')
    print(f'Results: {results_dir}')
    print(f'Markers: {N_MARKERS} ({", ".join(MARKER_NAMES)})')
    print(f'FPR targets: {FPR_TARGETS}')
    print('=' * 60)

    # Load data
    print('\n--- Loading texts ---')
    all_marked, all_unmarked = load_texts(scenarios)

    print('\n--- Creating/loading splits ---')
    splits = make_splits(all_marked, all_unmarked)

    # Extract activations
    if not args.skip_extraction:
        print('\n--- Loading Qwen 2.5 7B ---')
        qwen_model, qwen_tokenizer, n_kv_heads, head_dim, group_size, readout_dim = load_qwen()

        print('\n--- Extracting activations ---')
        extract_all_activations(
            all_marked, all_unmarked, splits, activations_dir,
            qwen_model, qwen_tokenizer,
            n_kv_heads, head_dim, group_size, readout_dim
        )

        # Free Qwen memory before training
        del qwen_model, qwen_tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print('\n--- Skipping extraction (using existing activations) ---')

    # Rename any non-seq_ files
    rename_existing_activations(activations_dir)

    # Verify files
    print('\n--- Activation file counts ---')
    for split in ['train', 'val', 'test']:
        split_dir = activations_dir / split
        if not split_dir.exists():
            print(f'  {split}: directory not found')
            continue
        print(f'  {split}:')
        for subdir in sorted(split_dir.iterdir()):
            if subdir.is_dir():
                n_files = len([f for f in os.listdir(subdir) if f.startswith('seq_')])
                print(f'    {subdir.name}: {n_files} files')

    # Build multilabel datasets
    print('\n--- Building multilabel datasets ---')
    raw_datasets = build_multilabel_datasets(activations_dir, MARKER_NAMES)

    train_ds = collate_multilabel(raw_datasets.get('train', []), 'train')
    val_ds = collate_multilabel(raw_datasets.get('val', []), 'val')

    if train_ds is None or val_ds is None:
        print('ERROR: Insufficient data for training')
        sys.exit(1)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4)

    # Train
    print('\n--- Training multilabel classifier ---')
    model, all_calibration, roc_data = train_multilabel_model(
        train_loader, val_loader, probes_dir, results_dir)

    # Build test dataset
    print('\n--- Building test dataset ---')
    test_dir = activations_dir / 'test'
    if test_dir.exists():
        test_datasets_info = []
        for marker_name in MARKER_NAMES:
            marker_dir = test_dir / marker_name
            if marker_dir.exists():
                n_files = len([f for f in os.listdir(marker_dir) if f.startswith('seq_') and f.endswith('.pt')])
                if n_files > 0:
                    from gavel.training.utils import WindowedSequenceDataset
                    ds = WindowedSequenceDataset(str(marker_dir), MARKER_TO_IDX[marker_name], SEQ_LEN, N_MARKERS)
                    test_datasets_info.append(('marked', marker_name, ds))

        unmarked_dir = test_dir / 'unmarked'
        if unmarked_dir.exists():
            n_files = len([f for f in os.listdir(unmarked_dir) if f.startswith('seq_') and f.endswith('.pt')])
            if n_files > 0:
                from gavel.training.utils import WindowedSequenceDataset
                ds = WindowedSequenceDataset(str(unmarked_dir), 0, SEQ_LEN, N_MARKERS)
                test_datasets_info.append(('unmarked', 'unmarked', ds))

        test_ds = collate_multilabel(test_datasets_info, 'test')
        if test_ds is not None:
            test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4)

            print('\n--- Evaluating on test set ---')
            evaluate_test_set(model, test_loader, all_calibration, results_dir)
        else:
            print('  WARNING: No test data available')
    else:
        print('  WARNING: No test directory found')

    print('\n' + '=' * 60)
    print('DONE. Multilabel classifier trained and evaluated.')
    print(f'Model saved to: {probes_dir}')
    print(f'Results saved to: {results_dir}')
    print('=' * 60)


if __name__ == '__main__':
    main()
