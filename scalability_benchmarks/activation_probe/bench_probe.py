#!/usr/bin/env python3
"""Rebuttal timing benchmark -- chat semantic-canary detector (USENIX Sec '27 #614).

Detector = the exact checkpoint behind the paper's chat results:
  agent_attribution_data/malicious/probes_30marker_turnlabel/best_rnn_model.pth
  (sha256 4f599783..., the hash recorded in the 180k score files),
  read-outs from Qwen2.5-7B-Instruct layers 11-23, windows of 5 tokens,
  3-layer bidirectional GRU, 30 sigmoid outputs, max over windows then over user turns.

Phases (results/probe_bench.json is rewritten after every phase):
  info    model sizes, parameter counts, GPU, memory after loading
  orig    the ORIGINAL scoring loop (score_seeded.py, one user turn at a time) on 2,000
          conversations -> per-conversation latency, comparable to the July 180k logs
  sweep   batched scoring, batch sizes 1..512 user turns, 1,000 conversations, 2 repeats
  check   batched vs original scores on the same conversations (must agree)
  gru     the GRU classifier alone on stored read-out windows
  ktest   k = 3, 5, 9 (5,000 conversations each, same base conversations)
  ref     plain Qwen prefill on the same inputs (what serving the request already costs)
  full    100,000 conversations (seeded k=5, shards 00-19), best batch size, N repeats

Batched scoring = same model, same weights, same read-out maths; only differences are
(1) many user turns per forward pass (right padding, causal mask => padding never
affects real tokens), (2) length-sorted batches, (3) the forward stops after layer 23,
the last layer the probe reads (layers 24-27 cannot change layers 11-23).
"""
import sys, os, json, time, argparse, hashlib, platform, socket, datetime, subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

# Paths default to the repository layout; override with SPEED_REPRO_ROOT / PROBE_DIR / SPEED_REPRO_OUT.
REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('SPEED_REPRO_ROOT', Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_benign_v2_fpr as E                                            # noqa: E402
from eval_lmsys_fpr import load_qwen, text_to_windows, SELECTED_LAYERS, SEQ_LEN, DEVICE  # noqa: E402

PROBES = Path(os.environ.get('PROBE_DIR', REPO_ROOT / 'models' / 'gavel_topicrnn'))
TEXTS = Path(os.environ.get('TEXTS_DIR', ROOT / 'data' / 'texts'))
EXPECTED_SHA = '4f5997839a434daaa2666c67983b03a4f7fd4904c1ff4a1d80d9da4dbb0398b8'
OUT = Path(os.environ.get('SPEED_REPRO_OUT', ROOT / 'results'))
RES = {}
TAG = ''


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def save():
    OUT.mkdir(parents=True, exist_ok=True)
    name = f'probe_bench_{TAG}.json' if TAG else 'probe_bench.json'
    tmp = OUT / (name + '.tmp')
    json.dump(RES, open(tmp, 'w'), indent=1)
    tmp.replace(OUT / name)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gb(x):
    return round(x / 1024 ** 3, 3)


def mem_reset():
    sync(); torch.cuda.reset_peak_memory_stats()


def mem_peak():
    return dict(peak_allocated_gb=gb(torch.cuda.max_memory_allocated()),
                peak_reserved_gb=gb(torch.cuda.max_memory_reserved()))


def stats(a):
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return {}
    return dict(n=int(a.size), mean=float(a.mean()), std=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                min=float(a.min()), p50=float(np.percentile(a, 50)), p90=float(np.percentile(a, 90)),
                p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)), max=float(a.max()))


# ----------------------------------------------------------------------------- data
def load_docs(k, shards):
    """User turns per conversation, same filter as score_seeded.score()."""
    docs = []
    for s in shards:
        for d in json.load(open(TEXTS / f'seeded_k{k}_shard{s:02d}.json')):
            turns = []
            for m in d.get('messages', []):
                if m.get('role') != 'user':
                    continue
                t = m.get('content') or ''
                if len(str(t).strip()) < 1:
                    continue
                turns.append(t)
            docs.append(turns)
    return docs


# ----------------------------------------------------------------------------- original path
def score_original(docs, probe, qwen, n_markers=30, BATCH=256):
    """Verbatim copy of seeded_180k/score_seeded.score(), plus per-conversation timing."""
    q, tok, nkv, hd, gs, rd = qwen
    docmax, lat = [], []
    for c in docs:
        sync(); t0 = time.perf_counter()
        best = np.zeros(n_markers, dtype=np.float32)
        for t in c:
            ws = text_to_windows(t, q, tok, nkv, hd, gs, rd)
            if not ws:
                continue
            X = torch.stack(list(ws))
            pr = []
            for i in range(0, len(X), BATCH):
                with torch.no_grad():
                    pr.append(torch.sigmoid(probe(X[i:i + BATCH].to(DEVICE))).float().cpu().numpy())
            tp = np.concatenate(pr).max(0)
            best = np.maximum(best, tp)
        docmax.append(best)
        sync(); lat.append(time.perf_counter() - t0)
    return np.stack(docmax), np.array(lat)


# ----------------------------------------------------------------------------- batched path
class Batched:
    def __init__(self, qwen, probe, n_markers=30, gru_batch=4096):
        self.model, self.tok, self.nkv, self.hd, self.gs, self.rd = qwen
        self.tok.padding_side = 'right'
        self.base = self.model.model
        self.full_layers = self.base.layers
        self.trunc_layers = nn.ModuleList(list(self.full_layers)[:max(SELECTED_LAYERS) + 1])
        self.probe = probe
        self.nm = n_markers
        self.gru_batch = gru_batch
        self.special = torch.tensor(sorted(set(self.tok.all_special_ids)), device=DEVICE)

    def set_layers(self, truncated):
        self.base.layers = self.trunc_layers if truncated else self.full_layers

    def set_attn(self, impl):
        self.model.config._attn_implementation = impl
        self.base.config._attn_implementation = impl

    @torch.no_grad()
    def readouts(self, texts):
        enc = self.tok(texts, return_tensors='pt', truncation=True, max_length=512,
                       padding=True).to(DEVICE)
        out = self.base(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                        output_attentions=True, use_cache=True)
        B, L = enc['input_ids'].shape
        pkv = out.past_key_values
        per = []
        for li in SELECTED_LAYERS:
            if hasattr(pkv, 'layers'):
                v = pkv.layers[li].values
            elif hasattr(pkv, 'value_cache'):
                v = pkv.value_cache[li]
            else:
                v = pkv[li][1]
            a = out.attentions[li]
            ag = a.view(B, self.nkv, self.gs, L, L).mean(dim=2)
            r = torch.matmul(ag, v)
            per.append(r.permute(0, 2, 1, 3).reshape(B, L, self.rd))
        R = torch.stack(per, dim=2)                                   # B, L, 13, 512 (fp16)
        keep = (~torch.isin(enc['input_ids'], self.special)) & enc['attention_mask'].bool()
        return R, keep

    def windows(self, R, keep):
        W, owner = [], []
        for i in range(R.shape[0]):
            x = R[i][keep[i]].float()                                 # same fp16->fp32 as original
            T = x.shape[0]
            if T == 0:
                continue
            x = x.reshape(T, -1)
            nw = (T + SEQ_LEN - 1) // SEQ_LEN
            pad = nw * SEQ_LEN - T
            if pad:
                x = torch.cat([x, x.new_zeros(pad, x.shape[1])])
            W.append(x.view(nw, SEQ_LEN, -1)); owner.append(torch.full((nw,), i, device=DEVICE))
        if not W:
            return None, None
        return torch.cat(W), torch.cat(owner)

    @torch.no_grad()
    def gru(self, W):
        outs = [torch.sigmoid(self.probe(W[i:i + self.gru_batch])) for i in range(0, len(W), self.gru_batch)]
        return torch.cat(outs)

    @torch.no_grad()
    def score_turns(self, texts):
        """-> (n_turns, 30) per-turn max probability, nan rows for empty turns; timings."""
        tm = {}
        sync(); t0 = time.perf_counter()
        R, keep = self.readouts(texts)
        sync(); t1 = time.perf_counter()
        W, owner = self.windows(R, keep)
        del R
        sync(); t2 = time.perf_counter()
        res = torch.full((len(texts), self.nm), float('nan'), device=DEVICE)
        if W is not None:
            P = self.gru(W)
            idx = owner.unsqueeze(1).expand(-1, self.nm)
            res = res.scatter_reduce(0, idx, P, reduce='amax', include_self=False)
        sync(); t3 = time.perf_counter()
        tm = dict(llm_readout=t1 - t0, windows=t2 - t1, gru=t3 - t2,
                  n_windows=0 if W is None else int(W.shape[0]),
                  real_tokens=int(keep.sum().item()))
        return res, tm

    def run(self, docs, bs, return_scores=False, label=''):
        """Score a list of conversations in length-sorted batches of `bs` user turns,
        splitting a batch in half on OOM."""
        flat, owner = [], []
        for di, turns in enumerate(docs):
            for t in turns:
                flat.append(t); owner.append(di)
        owner = np.array(owner)
        sync(); t_tok0 = time.perf_counter()
        lens = np.array([len(x) for x in self.tok(flat, truncation=True, max_length=512)['input_ids']])
        t_tok = time.perf_counter() - t_tok0
        order = np.argsort(-lens, kind='stable')
        turn_scores = np.full((len(flat), self.nm), np.nan, dtype=np.float32)
        batches, n_oom = [], 0
        mem_reset()
        sync(); T0 = time.perf_counter()
        queue = [order[i:i + bs] for i in range(0, len(order), bs)]
        while queue:
            ids = queue.pop(0)
            try:
                sync(); b0 = time.perf_counter()
                res, tm = self.score_turns([flat[i] for i in ids])
                turn_scores[ids] = res.float().cpu().numpy()
                sync(); tm['total'] = time.perf_counter() - b0
                tm['n_turns'] = int(len(ids)); tm['max_len'] = int(lens[ids].max())
                batches.append(tm)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); n_oom += 1
                if len(ids) == 1:
                    raise
                h = len(ids) // 2
                queue = [ids[:h], ids[h:]] + queue
        sync(); wall = time.perf_counter() - T0
        docmax = np.zeros((len(docs), self.nm), dtype=np.float32)
        valid = ~np.isnan(turn_scores).any(1)
        for i in np.where(valid)[0]:
            docmax[owner[i]] = np.maximum(docmax[owner[i]], turn_scores[i])
        tot = lambda k: float(sum(b[k] for b in batches))
        n_tok = int(sum(b['real_tokens'] for b in batches))
        out = dict(label=label, batch_size=bs, n_conversations=len(docs), n_user_turns=len(flat),
                   real_tokens=n_tok, n_windows=int(sum(b['n_windows'] for b in batches)),
                   wall_s=wall, conv_per_s=len(docs) / wall, turns_per_s=len(flat) / wall,
                   tokens_per_s=n_tok / wall, ms_per_conv=1000 * wall / len(docs),
                   us_per_token=1e6 * wall / max(n_tok, 1),
                   time_split_s=dict(llm_readout=tot('llm_readout'), windows=tot('windows'),
                                     gru=tot('gru'), other=wall - tot('llm_readout') - tot('windows') - tot('gru')),
                   pretokenize_lengths_s=t_tok, n_batches=len(batches), n_oom_splits=n_oom,
                   batch_ms_per_turn=stats([1000 * b['total'] / b['n_turns'] for b in batches]),
                   **mem_peak())
        if return_scores:
            return out, docmax
        return out

    @torch.no_grad()
    def prefill_ref(self, docs, bs, label='ref'):
        """Plain serving-style prefill: all 28 layers, SDPA attention, no read-outs,
        lm_head on the last position only. Same inputs and batching as run()."""
        self.set_layers(False); self.set_attn('sdpa')
        flat = [t for turns in docs for t in turns]
        lens = np.array([len(x) for x in self.tok(flat, truncation=True, max_length=512)['input_ids']])
        order = np.argsort(-lens, kind='stable')
        mem_reset(); sync(); T0 = time.perf_counter(); n_tok = 0
        for i in range(0, len(order), bs):
            ids = order[i:i + bs]
            enc = self.tok([flat[j] for j in ids], return_tensors='pt', truncation=True,
                           max_length=512, padding=True).to(DEVICE)
            h = self.base(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'],
                          use_cache=True).last_hidden_state
            last = enc['attention_mask'].sum(1) - 1
            _ = self.model.lm_head(h[torch.arange(h.shape[0], device=DEVICE), last])
            n_tok += int(enc['attention_mask'].sum().item())
        sync(); wall = time.perf_counter() - T0
        self.set_attn('eager'); self.set_layers(True)
        return dict(label=label, batch_size=bs, n_conversations=len(docs), n_user_turns=len(flat),
                    tokens=n_tok, wall_s=wall, conv_per_s=len(docs) / wall,
                    tokens_per_s=n_tok / wall, ms_per_conv=1000 * wall / len(docs), **mem_peak())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-full', type=int, default=100_000)
    ap.add_argument('--full-repeats', type=int, default=3)
    ap.add_argument('--n-orig', type=int, default=2000)
    ap.add_argument('--sweep', type=int, nargs='+', default=[1, 8, 32, 64, 128, 256, 512])
    ap.add_argument('--n-sweep', type=int, default=1000)
    ap.add_argument('--n-ktest', type=int, default=5000)
    ap.add_argument('--phases', nargs='+',
                    default=['info', 'orig', 'sweep', 'check', 'gru', 'ktest', 'ref', 'full'])
    ap.add_argument('--smoke', action='store_true', help='tiny sizes, for a first check')
    ap.add_argument('--tag', default='', help='suffix for the results file (parallel jobs)')
    ap.add_argument('--bs', type=int, default=64, help='batch size if no sweep is run')
    a = ap.parse_args()
    global TAG
    TAG = a.tag
    if a.smoke:
        a.n_full, a.full_repeats, a.n_orig, a.n_sweep, a.n_ktest = 300, 1, 30, 60, 60
        a.sweep = [1, 64]
    global OUT
    if a.smoke:
        OUT = OUT / 'smoke'

    RES['meta'] = dict(started=datetime.datetime.now().isoformat(timespec='seconds'),
                       host=socket.gethostname(), argv=sys.argv, torch=torch.__version__,
                       cuda=torch.version.cuda, python=platform.python_version(),
                       slurm_job=os.environ.get('SLURM_JOB_ID'))
    import transformers
    RES['meta']['transformers'] = transformers.__version__
    probe_path = PROBES / 'best_rnn_model.pth'
    sha = sha256(probe_path)
    assert sha == EXPECTED_SHA, f'wrong probe checkpoint {sha}'
    RES['meta']['probe_sha256'] = sha

    probe, _thr, markers = E.load_probe_dir(PROBES)
    assert len(markers) == 30
    qwen = load_qwen()
    q = qwen[0]
    B = Batched(qwen, probe)
    B.set_layers(True)

    n_full_shards = (a.n_full + 4999) // 5000
    docs_full = load_docs(5, range(min(n_full_shards, 36)))[:a.n_full]
    RES['meta']['corpus'] = dict(source='seeded_180k/texts seeded_k5_shard00..', n=len(docs_full),
                                 user_turns=int(sum(len(d) for d in docs_full)),
                                 mean_turns_per_conv=float(np.mean([len(d) for d in docs_full])))
    print(f'corpus: {len(docs_full):,} conversations, {RES["meta"]["corpus"]["user_turns"]:,} user turns', flush=True)

    if 'info' in a.phases:
        B.set_layers(False)                    # count the FULL model
        n_q = sum(p.numel() for p in q.parameters())
        q_bytes = sum(p.numel() * p.element_size() for p in q.parameters())
        B.set_layers(True)
        n_p = sum(p.numel() for p in probe.parameters())
        n_q_used = sum(p.numel() for p in B.trunc_layers.parameters()) + q.model.embed_tokens.weight.numel()
        RES['info'] = dict(
            gpu=torch.cuda.get_device_name(0),
            gpu_total_gb=gb(torch.cuda.get_device_properties(0).total_memory),
            qwen_id='Qwen/Qwen2.5-7B-Instruct', qwen_dtype=str(next(q.parameters()).dtype),
            qwen_params=n_q, qwen_param_gb=gb(q_bytes),
            qwen_params_used_layers_0_23_plus_embed=n_q_used,
            probe_params=n_p, probe_param_mb=round(sum(p.numel() * p.element_size() for p in probe.parameters()) / 1024 ** 2, 2),
            probe_file_mb=round(probe_path.stat().st_size / 1024 ** 2, 2),
            probe_arch='bidirectional GRU, 3 layers, hidden 256, input 13x512=6656, 30 outputs',
            gpu_mem_after_load_gb=gb(torch.cuda.memory_allocated()))
        try:
            RES['info']['nvidia_smi'] = subprocess.run(
                ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            RES['info']['nvidia_smi'] = repr(e)
        print(json.dumps(RES['info'], indent=1), flush=True); save()

    docs_orig = docs_full[:a.n_orig]
    if 'orig' in a.phases:
        print('[orig] original one-turn-at-a-time loop ...', flush=True)
        B.set_layers(False)                    # original runs the full model
        _ = score_original(docs_orig[:5], probe, qwen)         # warm-up
        mem_reset()
        D_orig, lat = score_original(docs_orig, probe, qwen)
        B.set_layers(True)
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / 'orig_docmax.npy', D_orig)
        RES['orig'] = dict(n_conversations=len(docs_orig), wall_s=float(lat.sum()),
                           conv_per_s=float(len(docs_orig) / lat.sum()),
                           latency_ms_per_conv=stats(1000 * lat), **mem_peak())
        print(json.dumps(RES['orig'], indent=1), flush=True); save()

    if 'sweep' in a.phases:
        docs_sw = docs_full[a.n_orig:a.n_orig + a.n_sweep]
        _ = B.run(docs_sw[:20], 32)            # warm-up
        RES['sweep'] = []
        for bs in a.sweep:
            for rep in range(2):
                try:
                    r = B.run(docs_sw, bs, label=f'sweep_bs{bs}_rep{rep}')
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); r = dict(label=f'sweep_bs{bs}_rep{rep}', batch_size=bs, oom=True)
                RES['sweep'].append(r)
                print(f'[sweep] bs={bs} rep={rep}: ' + (f"{r['conv_per_s']:.1f} conv/s, {r['peak_allocated_gb']} GB peak"
                                                        if 'conv_per_s' in r else 'OOM'), flush=True)
                save()
    ok = [r for r in RES.get('sweep', []) if 'conv_per_s' in r and r.get('n_oom_splits', 0) == 0]
    best_bs = max(ok, key=lambda r: r['conv_per_s'])['batch_size'] if ok else a.bs
    RES['best_batch_size'] = best_bs
    print(f'best batch size: {best_bs}', flush=True)

    if 'check' in a.phases and (OUT / 'orig_docmax.npy').exists():
        D_orig = np.load(OUT / 'orig_docmax.npy')
        n = min(len(D_orig), 500)
        _, D_b = B.run(docs_orig[:n], best_bs, return_scores=True, label='check')
        d = np.abs(D_b - D_orig[:n])
        RES['check'] = dict(n_conversations=n, max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                            frac_scores_diff_gt_0_01=float((d > 0.01).mean()),
                            frac_decisions_flip_at_0_5=float(((D_b >= 0.5) != (D_orig[:n] >= 0.5)).mean()))
        print('[check]', RES['check'], flush=True); save()

    if 'gru' in a.phases:
        # collect real read-out windows from conversations, then time the GRU alone
        docs_g = docs_full[a.n_orig:a.n_orig + 400]
        flat = [t for turns in docs_g for t in turns]
        Ws = []
        for i in range(0, len(flat), 64):
            R, keep = B.readouts(flat[i:i + 64]); W, _ = B.windows(R, keep); del R
            if W is not None:
                Ws.append(W.half())
        Wall = torch.cat(Ws)
        n_conv_equiv = len(docs_g)
        RES['gru'] = dict(n_windows=int(Wall.shape[0]), from_conversations=n_conv_equiv,
                          windows_per_conv=float(Wall.shape[0] / n_conv_equiv), runs=[])
        for gbs in [256, 1024, 4096, 16384]:
            times = []
            B.gru_batch = gbs
            _ = B.gru(Wall[:gbs].float())
            mem_reset()
            for rep in range(5):
                sync(); t0 = time.perf_counter()
                for j in range(0, Wall.shape[0], gbs):
                    _ = torch.sigmoid(probe(Wall[j:j + gbs].float()))
                sync(); times.append(time.perf_counter() - t0)
            t = np.array(times)
            RES['gru']['runs'].append(dict(gru_batch=gbs, wall_s=stats(t),
                                           windows_per_s=float(Wall.shape[0] / t.mean()),
                                           conv_per_s=float(n_conv_equiv / t.mean()),
                                           us_per_conv=float(1e6 * t.mean() / n_conv_equiv), **mem_peak()))
            print(f'[gru] batch {gbs}: {Wall.shape[0] / t.mean():,.0f} windows/s', flush=True)
        B.gru_batch = 4096
        del Wall, Ws; torch.cuda.empty_cache(); save()

    if 'ktest' in a.phases:
        RES['ktest'] = []
        for k in [3, 5, 9]:
            dk = load_docs(k, [0])[:a.n_ktest]
            for rep in range(3):
                r = B.run(dk, best_bs, label=f'k{k}_rep{rep}'); r['k'] = k
                RES['ktest'].append(r)
                print(f'[ktest] k={k} rep={rep}: {r["conv_per_s"]:.1f} conv/s', flush=True)
            save()

    if 'ref' in a.phases:
        docs_sw = docs_full[a.n_orig:a.n_orig + a.n_sweep]
        RES['ref'] = []
        _ = B.prefill_ref(docs_sw[:20], best_bs)
        for rep in range(3):
            RES['ref'].append(B.prefill_ref(docs_sw, best_bs, label=f'ref_rep{rep}'))
            RES['ref'].append(B.run(docs_sw, best_bs, label=f'detector_same_inputs_rep{rep}'))
            print(f"[ref] prefill {RES['ref'][-2]['conv_per_s']:.1f} conv/s vs detector "
                  f"{RES['ref'][-1]['conv_per_s']:.1f} conv/s", flush=True)
            save()

    if 'full' in a.phases:
        RES['full'] = []
        for rep in range(a.full_repeats):
            r = B.run(docs_full, best_bs, label=f'full_rep{rep}')
            RES['full'].append(r)
            print(f'[full] rep={rep}: {r["n_conversations"]:,} conversations in {r["wall_s"] / 60:.1f} min '
                  f'= {r["conv_per_s"]:.1f} conv/s, peak {r["peak_allocated_gb"]} GB', flush=True)
            save()

    RES['meta']['finished'] = datetime.datetime.now().isoformat(timespec='seconds')
    save()
    print('BENCH DONE', flush=True)


if __name__ == '__main__':
    main()
