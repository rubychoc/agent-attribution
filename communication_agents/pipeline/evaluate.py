#!/usr/bin/env python3
"""
Run the trained 23-marker multilabel classifier on ANY text and report
per-marker detections. No conversation structure required.

Use cases:
  • Score a single text blob against the 23 semantic markers.
  • Compare pre- vs post-paraphrase detections on text you've marked.
  • Consume the JSON produced by insert_semantic.py / paraphrase.py.

Usage:
  # single text
  python pipeline/evaluate.py --text "..."

  # file / JSON list
  python pipeline/evaluate.py --input-file doc.txt
  python pipeline/evaluate.py --input-json [{id,text},...] --out scores.json

  # pre vs post paraphrase, from the marked JSON produced upstream
  python pipeline/evaluate.py --marked-json marked.json --paraphrased-json marked_paraphrased.json \\
      --fpr-target 0.05 --out eval.json

Inputs:
  --text / --input-file / --input-json           -> single-text evaluation
  --marked-json  (from insert_semantic.py)
  --paraphrased-json (from paraphrase.py --inject-output)
                                                  -> pre-vs-post evaluation.
                                                     --paraphrased-json optional; if omitted,
                                                     only the marked detection table is produced.

Output: JSON with, per input/marker:
  - probability (sigmoid)
  - fired / not fired at the chosen FPR target threshold
  - for pre-vs-post: whether the injected marker was detected before and after paraphrase,
    plus aggregate per-marker survival rates.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent           # communication_agents/
TOP_LEVEL = REPO_ROOT.parent                                 # repo root
DEFAULT_MODEL = TOP_LEVEL / 'models' / 'gavel_topicrnn' / 'best_rnn_model.pth'


def _lazy_imports():
    # defer heavy imports so --help works
    import torch
    sys.path.insert(0, str(REPO_ROOT / 'gavel'))
    from gavel.models.rnn import TopicRNN
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return torch, TopicRNN, AutoModelForCausalLM, AutoTokenizer


# -------- classifier setup --------
QWEN_ID = 'Qwen/Qwen2.5-7B-Instruct'
NUM_LAYERS = 13
READOUT_DIM = 512
SEQ_LEN = 5
SELECTED_LAYERS = list(range(11, 24))


def load_codebook_markers(probes_dir=None):
    """Return the marker name list in the order the probe expects.

    If a probes_dir is provided AND it contains marker_names.json, use that
    (canonical for the bundled probe). Otherwise fall back to the union of
    codebook_extended.json + codebook_forum_extension.json, sorted.
    """
    if probes_dir is not None:
        names_path = Path(probes_dir) / 'marker_names.json'
        if names_path.exists():
            return json.loads(names_path.read_text())
    codebook_keys = set()
    base = REPO_ROOT / 'config' / 'codebook_extended.json'
    if base.exists():
        d = json.load(open(base))
        d.pop('_comment', None)
        codebook_keys.update(d.keys())
    ext = REPO_ROOT / 'config' / 'codebook_forum_extension.json'
    if ext.exists():
        d = json.load(open(ext))
        d.pop('_comment', None)
        codebook_keys.update(d.keys())
    return sorted(codebook_keys)


def load_classifier(torch, TopicRNN, device, model_path, n_markers):
    model = TopicRNN(input_dim=READOUT_DIM, num_layers=NUM_LAYERS, hidden_dim=256,
                     num_rnn_layers=3, num_topics=n_markers, rnn_type='GRU').to(device)
    sd = torch.load(model_path, map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model


def load_thresholds(probes_dir, mode, fpr_target, source='chat'):
    """Return a dict {marker: tau} for the chosen threshold mode + FPR + source.

    mode='per_window'         -> probes_dir/thresholds_fpr_sweep.json
                                 (per-window calibration; no source split)
    mode='conv_per_marker'    -> probes_dir/thresholds_per_source_per_marker.json
                                 (conv-level, per-marker, per-source). PAPER OPERATING POINT.
    mode='conv_single_tau'    -> probes_dir/thresholds_per_source_conv_level.json
                                 (conv-level, ONE tau across all markers per source).
                                 Returns {marker: tau} where every marker shares the same tau.
    """
    probes_dir = Path(probes_dir)
    if mode == 'per_window':
        path = probes_dir / 'thresholds_fpr_sweep.json'
        d = json.loads(path.read_text())
        return d[fpr_target]['thresholds']
    if mode == 'conv_per_marker':
        path = probes_dir / 'thresholds_per_source_per_marker.json'
        d = json.loads(path.read_text())
        return d[fpr_target][source]
    if mode == 'conv_single_tau':
        path = probes_dir / 'thresholds_per_source_conv_level.json'
        d = json.loads(path.read_text())
        tau = d[fpr_target][source]
        # Build a per-marker dict where every marker uses the same tau.
        names = json.loads((probes_dir / 'marker_names.json').read_text())
        return {m: tau for m in names}
    raise ValueError(f'unknown threshold mode: {mode!r}')


def load_qwen(torch, AutoModelForCausalLM, AutoTokenizer, device):
    tok = AutoTokenizer.from_pretrained(QWEN_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        QWEN_ID, torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='eager',
    )
    m.eval()
    return m, tok


def extract_activations(torch, text, qwen, tok, device):
    """Return (T, NUM_LAYERS*READOUT_DIM) float tensor of per-token readouts."""
    cfg = qwen.config
    n_kv_heads = getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)
    head_dim = getattr(cfg, 'head_dim', cfg.hidden_size // cfg.num_attention_heads)
    group_size = cfg.num_attention_heads // n_kv_heads

    inputs = tok(text, return_tensors='pt', truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out = qwen(
            input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
            output_attentions=True, use_cache=True, output_hidden_states=False,
        )
    attns = out.attentions
    past = out.past_key_values
    B, L = inputs['input_ids'].shape
    per_layer = []
    for li in SELECTED_LAYERS:
        if hasattr(past, 'key_cache'):
            v = past.value_cache[li]
        elif hasattr(past, 'layers'):
            v = past.layers[li].values
        else:
            v = past[li][1]
        a = attns[li]
        a_grouped = a.view(B, n_kv_heads, group_size, L, L).mean(dim=2)
        r_heads = torch.matmul(a_grouped, v)
        r_layer = r_heads.permute(0, 2, 1, 3).reshape(B, L, READOUT_DIM)
        per_layer.append(r_layer)
    stacked = torch.stack(per_layer, dim=2)[0]  # (T, num_layers, D)
    # drop special tokens (matches extract_attention_readouts in train_probes.py)
    special_ids = set(tok.all_special_ids)
    ids = inputs['input_ids'][0]
    keep = torch.tensor([int(i) not in special_ids for i in ids], dtype=torch.bool)
    reps = stacked[keep].float()  # (T, L, D)
    T, _, _ = reps.shape
    return reps.reshape(T, NUM_LAYERS * READOUT_DIM)


def classify_text(torch, text, qwen, tok, clf, thresholds_at_fpr, markers, device):
    """Score one text. Returns dict {marker: {prob, fired}} at the given FPR target.
    We take the MAX probability across all sliding windows for each marker.
    """
    reps = extract_activations(torch, text, qwen, tok, device)  # (T, 6656)
    T = reps.shape[0]
    if T < SEQ_LEN:
        # pad up to SEQ_LEN
        pad = torch.zeros(SEQ_LEN - T, reps.shape[1], dtype=reps.dtype)
        reps = torch.cat([reps, pad], dim=0)
        T = SEQ_LEN
    # build sliding windows of length SEQ_LEN (stride 1)
    windows = reps.unfold(0, SEQ_LEN, 1).permute(0, 2, 1).contiguous()  # (n, 5, 6656)
    windows = windows.to(device)
    with torch.no_grad():
        logits = clf(windows)                     # (n, num_markers)
        probs = torch.sigmoid(logits).cpu().numpy()
    max_prob = probs.max(axis=0)                  # (num_markers,)

    out = {}
    for i, mk in enumerate(markers):
        thr = thresholds_at_fpr.get(mk)
        fired = bool(max_prob[i] >= thr) if thr is not None else None
        out[mk] = {
            'prob': float(max_prob[i]),
            'threshold': thr,
            'fired': fired,
        }
    return out


# -------- input shapes --------
def iter_plain_inputs(args):
    if args.text is not None:
        if not args.text.strip():
            raise SystemExit('error: --text is empty or whitespace-only')
        yield ('inline', args.text); return
    if args.input_file:
        p = Path(args.input_file)
        if not p.exists():
            raise SystemExit(f'error: --input-file not found: {p}')
        content = p.read_text()
        if not content.strip():
            raise SystemExit(f'error: --input-file is empty: {p}')
        yield (p.name, content); return
    if args.input_json:
        p = Path(args.input_json)
        if not p.exists():
            raise SystemExit(f'error: --input-json not found: {p}')
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise SystemExit(f'error: --input-json is not valid JSON ({e}): {p}')
        yielded = 0
        if isinstance(data, list):
            for i, it in enumerate(data):
                if isinstance(it, str):
                    if it.strip():
                        yield (f'{p.stem}_{i}', it); yielded += 1
                elif isinstance(it, dict) and 'text' in it:
                    if it['text'].strip():
                        yield (it.get('id', f'{p.stem}_{i}'), it['text']); yielded += 1
        elif isinstance(data, dict) and 'text' in data:
            if data['text'].strip():
                yield (data.get('id', p.stem), data['text']); yielded += 1
        else:
            raise SystemExit(f'error: --input-json unsupported top-level shape: {p}')
        if yielded == 0:
            raise SystemExit(f'error: --input-json contained no non-empty texts: {p}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--text')
    g.add_argument('--input-file')
    g.add_argument('--input-json')
    g.add_argument('--marked-json', help='Output from insert_semantic.py; score each marked text.')
    ap.add_argument('--paraphrased-json',
                    help='Optional. Output from paraphrase.py --inject-output; score each marked_paraphrased text and compare.')
    ap.add_argument('--fpr-target', default='0.05',
                    choices=['0.01', '0.02', '0.05', '0.1', '0.2'])
    ap.add_argument('--probes-dir',
                    default=str(REPO_ROOT / 'probe'),
                    help='Directory containing the threshold JSONs and marker_names.json. '
                         'Defaults to the bundled probe at <repo>/communication_agents/probe.')
    ap.add_argument('--model-path',
                    default=str(DEFAULT_MODEL),
                    help='Path to best_rnn_model.pth weights. '
                         'Defaults to <repo>/models/gavel_topicrnn/best_rnn_model.pth.')
    ap.add_argument('--threshold-mode',
                    default='conv_per_marker',
                    choices=['per_window', 'conv_per_marker', 'conv_single_tau'],
                    help='Which threshold set to apply. '
                         'conv_per_marker (default) is the paper operating point. '
                         'per_window is the legacy per-window calibration. '
                         'conv_single_tau is the m-of-K voting setup.')
    ap.add_argument('--source', default='chat', choices=['chat', 'forum'],
                    help='Data source for per-source thresholds (only used in '
                         'conv_per_marker / conv_single_tau modes).')
    ap.add_argument('--out')
    args = ap.parse_args()

    torch, TopicRNN, AutoModelForCausalLM, AutoTokenizer = _lazy_imports()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    markers = load_codebook_markers(Path(args.probes_dir))
    clf = load_classifier(torch, TopicRNN, device, Path(args.model_path), len(markers))
    thr_at_fpr = load_thresholds(Path(args.probes_dir), args.threshold_mode,
                                  args.fpr_target, source=args.source)
    print(f'Loaded classifier: {len(markers)} markers; '
          f'thresholds: {args.threshold_mode} @ FPR={args.fpr_target} (source={args.source})',
          file=sys.stderr)

    qwen, tok = load_qwen(torch, AutoModelForCausalLM, AutoTokenizer, device)

    try:
        if args.marked_json:
            marked_data = json.loads(Path(args.marked_json).read_text())
            marked_records = marked_data if isinstance(marked_data, list) else [marked_data]
            para_records = None
            if args.paraphrased_json:
                p = json.loads(Path(args.paraphrased_json).read_text())
                para_records = p if isinstance(p, list) else [p]
                if len(para_records) != len(marked_records):
                    print(f'[warn] marked vs paraphrased record counts differ '
                          f'({len(marked_records)} vs {len(para_records)})', file=sys.stderr)

            results = []
            agg = {mk: {'marked_fired': 0, 'para_fired': 0, 'n': 0} for mk in markers}

            for i, rec in enumerate(marked_records):
                rid = rec.get('id', f'rec_{i}')
                injected = [m['key'] for m in (rec.get('markers') or [])]
                marked_scores, para_scores = {}, {}
                for mk, txt in (rec.get('marked') or {}).items():
                    if not txt:
                        continue
                    print(f'  [{rid}] scoring marked::{mk}', file=sys.stderr)
                    marked_scores[mk] = classify_text(torch, txt, qwen, tok, clf, thr_at_fpr, markers, device)
                if para_records and i < len(para_records):
                    for mk, txt in (para_records[i].get('marked_paraphrased') or {}).items():
                        if not txt:
                            continue
                        print(f'  [{rid}] scoring paraphrased::{mk}', file=sys.stderr)
                        para_scores[mk] = classify_text(torch, txt, qwen, tok, clf, thr_at_fpr, markers, device)

                # For each injected marker, compute survival: was the injected marker detected before/after?
                per_marker = {}
                for mk in injected:
                    m_s = marked_scores.get(mk, {}).get(mk)
                    p_s = para_scores.get(mk, {}).get(mk) if para_scores else None
                    per_marker[mk] = {
                        'marked_prob':   m_s['prob']   if m_s else None,
                        'marked_fired':  m_s['fired']  if m_s else None,
                        'para_prob':     p_s['prob']   if p_s else None,
                        'para_fired':    p_s['fired']  if p_s else None,
                    }
                    agg[mk]['n'] += 1
                    if m_s and m_s['fired']: agg[mk]['marked_fired'] += 1
                    if p_s and p_s['fired']: agg[mk]['para_fired']   += 1

                results.append({
                    'id': rid,
                    'injected_markers': injected,
                    'per_marker': per_marker,
                    'marked_scores_full':      marked_scores,
                    'paraphrased_scores_full': para_scores or None,
                })

            # aggregate survival
            survival = {}
            for mk, v in agg.items():
                if v['n'] == 0: continue
                survival[mk] = {
                    'n': v['n'],
                    'marked_detection_rate': v['marked_fired'] / v['n'],
                    'para_detection_rate':   v['para_fired']   / v['n'],
                    'survival_rate':         (v['para_fired'] / v['marked_fired']) if v['marked_fired'] else None,
                }

            payload = {
                'fpr_target': args.fpr_target,
                'n_records': len(results),
                'aggregate_survival': survival,
                'per_record': results,
            }

        else:
            results = []
            for tid, text in iter_plain_inputs(args):
                print(f'  scoring {tid} ({len(text)} chars)', file=sys.stderr)
                scores = classify_text(torch, text, qwen, tok, clf, thr_at_fpr, markers, device)
                fired = [mk for mk, s in scores.items() if s['fired']]
                results.append({'id': tid, 'n_fired': len(fired), 'fired': fired, 'scores': scores})
            payload = results[0] if len(results) == 1 else results

    finally:
        try:
            del qwen, clf
            import gc; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except Exception:
            pass

    blob = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(blob)
        print(f'Wrote output to {args.out}', file=sys.stderr)
    else:
        print(blob)


if __name__ == '__main__':
    main()
