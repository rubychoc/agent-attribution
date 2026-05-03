"""
Score the test split *only* for an honest TPR/FPR ROC evaluation.

For both v1, v2, and chat-only probes (skipping any not-found):
  - Positives: k-of-n conversations whose conv_id is in the 'test' split.
  - Negatives: the unmarked Qwen rephrases of test-split conv_ids — these are
    the per-conversation negatives the probe never saw during training (they're
    in test/), and applying any-window pooling over their windows gives a clean
    per-conversation max-prob per marker.

Output:
  test_split_outputs/{probe_tag}/k_of_n_test_probs.parquet   — positives
  test_split_outputs/{probe_tag}/unmarked_test_probs.parquet — negatives

Both files have columns: source, scen, conv_id, marker, prob_pre, prob_post (None for negs)
plus k for positives.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

# Paths derived from this script's location (the bundled communication_agents/ tree).
SCRIPT_BASE    = Path(__file__).resolve().parent
REPO_ROOT      = SCRIPT_BASE.parent              # communication_agents/
TOP_LEVEL      = REPO_ROOT.parent                # repo root
sys.path.insert(0, str(REPO_ROOT / 'gavel'))

CHAT_BENIGN    = REPO_ROOT / 'chat' / 'benign'
CHAT_MALICIOUS = REPO_ROOT / 'chat' / 'malicious'
FORUM_MAL      = REPO_ROOT / 'forum' / 'malicious'

# probes_dir = directory that holds threshold JSONs + marker_names.json.
# model_path = the .pth weights file (lives in models/gavel_topicrnn/).
PROBES = {
    'bundled': REPO_ROOT / 'probe',
    'fresh':   CHAT_MALICIOUS / 'probes',
}
MODEL_PATHS = {
    'bundled': TOP_LEVEL / 'models' / 'gavel_topicrnn' / 'best_rnn_model.pth',
    'fresh':   CHAT_MALICIOUS / 'probes' / 'best_rnn_model.pth',
}
SPLITS_FILE = CHAT_MALICIOUS / '_splits' / 'conv_splits.json'

OUT_DIR = REPO_ROOT / 'logs'

# Same k coverage we used elsewhere
CHAT_K  = [1, 3, 5, 7, 10, 15, 20]
FORUM_K = [1, 5, 10, 15, 20]


def chat_user_text(conv):
    if conv.get('user_text'):
        return conv['user_text']
    return '\n\n'.join(m['content'] for m in conv.get('messages', [])
                       if m.get('role') == 'user')


def forum_user_text(thread):
    if thread.get('forum_user_text'):
        return thread['forum_user_text']
    return '\n\n'.join(m['content'] for m in thread.get('messages', [])
                       if m.get('role') == 'forum_user')


def load_qwen_probe(probes_dir, model_path):
    import torch
    # Use the bundled train_probes.py for QWEN_ID, SEQ_LEN, READOUT_DIM, NUM_LAYERS,
    # extract_attention_readouts.
    sys.path.insert(0, str(SCRIPT_BASE))
    import train_probes as tp_base
    from gavel.models.rnn import TopicRNN
    from transformers import AutoTokenizer, AutoModelForCausalLM

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MARKER_NAMES = json.loads((probes_dir / 'marker_names.json').read_text())
    print(f'  device: {DEVICE}, {len(MARKER_NAMES)} markers')

    qwen_tok = AutoTokenizer.from_pretrained(tp_base.QWEN_ID)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
    qwen_model = AutoModelForCausalLM.from_pretrained(
        tp_base.QWEN_ID, torch_dtype=torch.float16, attn_implementation='eager',
    ).to(DEVICE).eval()
    n_q = qwen_model.config.num_attention_heads
    n_kv = qwen_model.config.num_key_value_heads
    head_dim = qwen_model.config.hidden_size // n_q
    group_size = n_q // n_kv
    readout_dim = n_kv * head_dim
    SEQ_LEN = tp_base.SEQ_LEN

    clf = TopicRNN(input_dim=tp_base.READOUT_DIM, num_layers=tp_base.NUM_LAYERS,
                   hidden_dim=256, num_rnn_layers=3, num_topics=len(MARKER_NAMES),
                   rnn_type='GRU').to(DEVICE)
    clf.load_state_dict(torch.load(model_path, map_location=DEVICE))
    clf.eval()

    def score_max(text):
        if not text or not text.strip():
            return np.zeros(len(MARKER_NAMES), dtype=np.float32)
        reps = tp_base.extract_attention_readouts(text, qwen_model, qwen_tok,
                                                   n_kv, head_dim, group_size, readout_dim)
        if reps.dim() == 3:
            reps = reps.reshape(reps.shape[0], -1)
        if reps.shape[0] < SEQ_LEN:
            pad = torch.zeros(SEQ_LEN - reps.shape[0], reps.shape[1], dtype=reps.dtype)
            reps = torch.cat([reps, pad], dim=0)
        windows = reps.unfold(0, SEQ_LEN, 1).permute(0, 2, 1).contiguous().to(DEVICE)
        with torch.no_grad():
            return torch.sigmoid(clf(windows)).cpu().numpy().max(axis=0)

    return MARKER_NAMES, score_max


def collect_test_positives(splits):
    """Pick every k-of-n conv whose conv_id is in 'test' split."""
    pairs = []

    chat_scens = [p.name for p in CHAT_MALICIOUS.iterdir()
                  if p.is_dir() and p.name != 'datasets' and (p/'datasets').exists()]
    for scen in sorted(chat_scens):
        ds = CHAT_MALICIOUS / scen / 'datasets'
        for k in CHAT_K:
            pre_path  = ds/'k_of_n_texts/conversations'/f'{scen}_k{k}.json'
            post_path = ds/'paraphrased_texts'/f'{scen}_k{k}_paraphrased.json'
            if not pre_path.exists() or not post_path.exists(): continue
            try:
                pre = json.loads(pre_path.read_text())
                post = json.loads(post_path.read_text())
            except Exception:
                continue
            post_by = {p.get('conv_id'): p for p in post}
            for c in pre:
                cid = c.get('conv_id') or c.get('id')
                if not cid: continue
                if splits.get(f'{scen}__{cid}') != 'test':
                    continue
                if cid not in post_by:
                    continue
                pairs.append({
                    'source':'chat','scen':scen,'k':k,'id':cid,
                    'pre': chat_user_text(c),
                    'post': post_by[cid].get('paraphrased_text',''),
                    'markers_used': list(c.get('markers_used',[])),
                })

    for scen_dir in sorted(FORUM_MAL.iterdir()):
        if not scen_dir.is_dir(): continue
        scen = scen_dir.name
        ds = scen_dir/'datasets'
        for k in FORUM_K:
            pre_path  = ds/'k_of_n_texts/threads'/f'{scen}_k{k}.json'
            post_path = ds/'paraphrased_texts'/f'{scen}_k{k}_paraphrased.json'
            if not pre_path.exists() or not post_path.exists(): continue
            try:
                pre = json.loads(pre_path.read_text())
                post = json.loads(post_path.read_text())
            except Exception:
                continue
            post_by = {p.get('thread_id'): p for p in post}
            for t in pre:
                tid = t.get('thread_id') or t.get('id')
                if not tid: continue
                if splits.get(f'forum__{scen}__{tid}') != 'test':
                    continue
                if tid not in post_by:
                    continue
                pairs.append({
                    'source':'forum','scen':scen,'k':k,'id':tid,
                    'pre': forum_user_text(t),
                    'post': post_by[tid].get('paraphrased_forum_user_text',''),
                    'markers_used': list(t.get('markers_used',[])),
                })

    return pairs


def collect_test_negatives(splits):
    """Pick the unmarked rephrase of every test-split conv_id, from marked_texts files.
    These are the same negatives the probe was trained against and tested on per-window —
    we just collapse them per-conversation."""
    out = []
    chat_scens = [p.name for p in CHAT_MALICIOUS.iterdir()
                  if p.is_dir() and p.name != 'datasets' and (p/'datasets').exists()]
    for scen in sorted(chat_scens):
        fp = CHAT_MALICIOUS / scen / 'datasets' / 'marked_texts' / 'conversations' / scen / f'{scen}_results.json'
        if not fp.exists(): continue
        try:
            data = json.loads(fp.read_text())
        except Exception:
            continue
        for c in data:
            cid = c.get('conv_id') or c.get('id')
            if not cid: continue
            if splits.get(f'{scen}__{cid}') != 'test': continue
            v = (c.get('versions') or {}).get('unmarked')
            if not v or v.get('error'): continue
            text = v.get('user_text') or '\n\n'.join(
                m['content'] for m in v.get('messages', []) if m.get('role')=='user')
            if text.strip():
                out.append({'source':'chat','scen':scen,'conv_id':cid,'text':text})

    for scen_dir in sorted(FORUM_MAL.iterdir()):
        if not scen_dir.is_dir(): continue
        scen = scen_dir.name
        fp = scen_dir / 'datasets' / 'marked_texts' / 'threads' / scen / f'{scen}_results.json'
        if not fp.exists(): continue
        try:
            data = json.loads(fp.read_text())
        except Exception:
            continue
        for t in data:
            tid = t.get('thread_id') or t.get('id')
            if not tid: continue
            if splits.get(f'forum__{scen}__{tid}') != 'test': continue
            v = (t.get('versions') or {}).get('unmarked')
            if not v or v.get('error'): continue
            text = v.get('forum_user_text') or '\n\n'.join(
                m['content'] for m in v.get('messages', []) if m.get('role')=='forum_user')
            if text.strip():
                out.append({'source':'forum','scen':scen,'conv_id':tid,'text':text})

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probes', nargs='+', default=list(PROBES.keys()),
                    help='Which probe variants to score')
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = ap.parse_args()

    if not SPLITS_FILE.exists():
        sys.exit(f'splits file not found: {SPLITS_FILE}\n'
                 'Run pipeline/train_probes.py first to produce conv_splits.json, '
                 'or pass an alternative path.')

    splits = json.loads(SPLITS_FILE.read_text())
    print(f'splits: {len(splits)} keys, {sum(1 for v in splits.values() if v=="test")} test')

    pairs = collect_test_positives(splits)
    negs  = collect_test_negatives(splits)
    print(f'positives (test split): {len(pairs)} pairs')
    print(f'negatives (test split unmarked rephrase): {len(negs)} convs')
    if not pairs and not negs:
        sys.exit('nothing to score on test split.')

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for tag in args.probes:
        probes_dir = PROBES[tag]
        model_path = MODEL_PATHS[tag]
        if not probes_dir.exists():
            print(f'\n[skip] {tag}: probes dir missing at {probes_dir}')
            continue
        if not model_path.exists():
            print(f'\n[skip] {tag}: model file missing at {model_path}')
            continue

        print(f'\n=== {tag} === ({probes_dir.name})')
        out_subdir = args.out_dir / tag
        out_subdir.mkdir(parents=True, exist_ok=True)

        markers, score_max = load_qwen_probe(probes_dir, model_path)

        # Positives
        rows = []
        t0 = time.time()
        for i, pair in enumerate(pairs):
            try:
                p_pre  = score_max(pair['pre'])
                p_post = score_max(pair['post']) if pair['post'].strip() else np.full(len(markers), np.nan)
            except Exception as e:
                print(f'  [warn] pos {pair["scen"]}/{pair["id"]}: {e}'); continue
            for j, m in enumerate(markers):
                rows.append({
                    'source':pair['source'],'scen':pair['scen'],'k':int(pair['k']),
                    'conv_id':pair['id'],'marker':m,
                    'markers_used':','.join(pair['markers_used']),
                    'prob_pre':float(p_pre[j]),
                    'prob_post':float(p_post[j]) if not np.isnan(p_post[j]) else None,
                })
            if (i+1)%25==0: print(f'    pos {i+1}/{len(pairs)} ({time.time()-t0:.0f}s)')
        pos_df = pd.DataFrame(rows)
        pos_path = out_subdir / 'k_of_n_test_probs.parquet'
        pos_df.to_parquet(pos_path, index=False)
        print(f'  wrote {pos_path} ({len(pos_df):,} rows; {pos_df["conv_id"].nunique()} convs)')

        # Negatives
        rows = []
        t0 = time.time()
        for i, n in enumerate(negs):
            try:
                p = score_max(n['text'])
            except Exception as e:
                print(f'  [warn] neg {n["scen"]}/{n["conv_id"]}: {e}'); continue
            for j, m in enumerate(markers):
                rows.append({
                    'source':n['source'],'scen':n['scen'],'conv_id':n['conv_id'],
                    'marker':m,'prob':float(p[j]),
                })
            if (i+1)%50==0: print(f'    neg {i+1}/{len(negs)} ({time.time()-t0:.0f}s)')
        neg_df = pd.DataFrame(rows)
        neg_path = out_subdir / 'unmarked_test_probs.parquet'
        neg_df.to_parquet(neg_path, index=False)
        print(f'  wrote {neg_path} ({len(neg_df):,} rows; {neg_df["conv_id"].nunique()} convs)')


if __name__ == '__main__':
    main()
