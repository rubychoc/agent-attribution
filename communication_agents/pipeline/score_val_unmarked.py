"""
Score the val-split unmarked rephrases at the per-conversation level. Used
to recalibrate per-marker thresholds at the conv level (not per-window).

For each probe in {v1, v2, chat-only}: write
  test_split_outputs/<tag>/unmarked_VAL_probs.parquet
columns: source, scen, conv_id, marker, prob (max across windows)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

# Paths derived from this script's location (the bundled communication_agents/ tree).
SCRIPT_BASE    = Path(__file__).resolve().parent
REPO_ROOT      = SCRIPT_BASE.parent              # communication_agents/
TOP_LEVEL      = REPO_ROOT.parent                # repo root (sibling of communication_agents/, models/)
sys.path.insert(0, str(REPO_ROOT / 'gavel'))

CHAT_MAL       = REPO_ROOT / 'chat' / 'malicious'
FORUM_MAL      = REPO_ROOT / 'forum' / 'malicious'

# probes_dir = directory that holds threshold JSONs + marker_names.json.
# model_path = the .pth weights file (lives in models/gavel_topicrnn/, outside this dir).
PROBES = {
    'bundled':    REPO_ROOT / 'probe',
    'fresh':      CHAT_MAL / 'probes',  # what train_probes.py just wrote
}
MODEL_PATHS = {
    'bundled':    TOP_LEVEL / 'models' / 'gavel_topicrnn' / 'best_rnn_model.pth',
    'fresh':      CHAT_MAL / 'probes' / 'best_rnn_model.pth',
}
SPLITS_FILE = CHAT_MAL / '_splits' / 'conv_splits.json'
OUT_DIR = REPO_ROOT / 'logs'


def collect_val_unmarked(splits):
    """Collect val-split unmarked text. If splits is None, take all unmarked convs."""
    out = []
    if CHAT_MAL.is_dir():
        chat_scens = [p.name for p in CHAT_MAL.iterdir()
                      if p.is_dir() and p.name != 'datasets' and not p.name.startswith('_')
                      and (p/'datasets').exists()]
        for scen in sorted(chat_scens):
            fp = CHAT_MAL/scen/'datasets'/'marked_texts'/'conversations'/scen/f'{scen}_results.json'
            if not fp.exists(): continue
            try:
                data = json.loads(fp.read_text())
            except Exception: continue
            for c in data:
                cid = c.get('conv_id') or c.get('id')
                if not cid: continue
                if splits is not None and splits.get(f'{scen}__{cid}') != 'val': continue
                v = (c.get('versions') or {}).get('unmarked')
                if not v or v.get('error'): continue
                text = v.get('user_text') or '\n\n'.join(
                    m['content'] for m in v.get('messages', []) if m.get('role')=='user')
                if text.strip():
                    out.append({'source':'chat','scen':scen,'conv_id':cid,'text':text})

    if FORUM_MAL.is_dir():
        for scen_dir in sorted(FORUM_MAL.iterdir()):
            if not scen_dir.is_dir(): continue
            scen = scen_dir.name
            fp = scen_dir/'datasets'/'marked_texts'/'threads'/scen/f'{scen}_results.json'
            if not fp.exists(): continue
            try:
                data = json.loads(fp.read_text())
            except Exception: continue
            for t in data:
                tid = t.get('thread_id') or t.get('id')
                if not tid: continue
                if splits is not None and splits.get(f'forum__{scen}__{tid}') != 'val': continue
                v = (t.get('versions') or {}).get('unmarked')
                if not v or v.get('error'): continue
                text = v.get('forum_user_text') or '\n\n'.join(
                    m['content'] for m in v.get('messages', []) if m.get('role')=='forum_user')
                if text.strip():
                    out.append({'source':'forum','scen':scen,'conv_id':tid,'text':text})
    return out


def load_qwen_probe(probes_dir, model_path):
    import torch
    # Use the bundled train_probes.py for QWEN_ID, SEQ_LEN, READOUT_DIM, NUM_LAYERS,
    # extract_attention_readouts.
    sys.path.insert(0, str(SCRIPT_BASE))
    import train_probes as tp_base
    from gavel.models.rnn import TopicRNN
    from transformers import AutoTokenizer, AutoModelForCausalLM

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MARKER_NAMES = json.loads((probes_dir/'marker_names.json').read_text())
    print(f'  device: {DEVICE}, {len(MARKER_NAMES)} markers')

    qwen_tok = AutoTokenizer.from_pretrained(tp_base.QWEN_ID)
    if qwen_tok.pad_token is None: qwen_tok.pad_token = qwen_tok.eos_token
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--probes', nargs='+', default=['bundled'],
                    choices=list(PROBES.keys()),
                    help='Which probe(s) to score with. "bundled" = the probe '
                         'shipped under <repo>/models/gavel_topicrnn/ + '
                         '<repo>/communication_agents/probe/; "fresh" = the '
                         'probe a reviewer just trained via train_probes.py.')
    ap.add_argument('--splits-file', default=str(SPLITS_FILE),
                    help='Path to conv_splits.json. If omitted/absent, ALL '
                         'unmarked convs are scored (treat the bundled set as val).')
    args = ap.parse_args()

    splits_path = Path(args.splits_file)
    splits = json.loads(splits_path.read_text()) if splits_path.exists() else None
    if splits is None:
        print(f'note: no splits file at {splits_path} — scoring ALL unmarked convs', file=sys.stderr)

    samples = collect_val_unmarked(splits)
    print(f'val unmarked samples: {len(samples)}')

    for tag in args.probes:
        probes_dir = PROBES[tag]
        model_path = MODEL_PATHS[tag]
        if not model_path.exists():
            print(f'\n[skip] {tag}: model file not found at {model_path}'); continue
        out_path = OUT_DIR / tag / 'unmarked_VAL_probs.parquet'
        out_path.parent.mkdir(parents=True, exist_ok=True)

        print(f'\n=== {tag} ===')
        markers, score_max = load_qwen_probe(probes_dir, model_path)
        rows = []
        t0 = time.time()
        for i, s in enumerate(samples):
            try:
                p = score_max(s['text'])
            except Exception as e:
                print(f'  [warn] {s["scen"]}/{s["conv_id"]}: {e}'); continue
            for j, m in enumerate(markers):
                rows.append({'source':s['source'],'scen':s['scen'],'conv_id':s['conv_id'],
                             'marker':m,'prob':float(p[j])})
            if (i+1)%50==0: print(f'  {i+1}/{len(samples)} ({time.time()-t0:.0f}s)')
        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False)
        print(f'  wrote {out_path} ({len(df):,} rows; {df["conv_id"].nunique()} convs)')


if __name__ == '__main__':
    main()
