#!/usr/bin/env python3
"""Rebuttal timing -- CLASSIFIER ONLY (no LLM in the timed part).

Argument: the vendor already computes the activations while serving its own model, so the only
extra cost of semantic detection is the small classifier (GAVEL-derived TopicRNN, 13M params).

1. Untimed preparation: run Qwen2.5-7B once over N real seeded k=5 conversations to get their real
   read-out windows (5 tokens x 6656 features each), exactly as the paper's detector builds them.
   These windows stay on the GPU (as activations would on the vendor's inference server).
2. Timed: the classifier alone, best case (large batches, inputs already on GPU in the classifier's
   dtype, no host transfer), batch sweep, fp32 (the paper's setting) and fp16/bf16 autocast, R repeats.
   Reported per window, per token (real user-turn tokens), per conversation.
3. Agreement fp16/bf16 vs fp32 (max |diff| of probabilities, decision flips at 0.5).
4. Streaming latency: one window per call (batch 1), the per-token online setting.
5. Secondary (not headline): our Python windowing step and the per-turn max, for transparency.
"""
import sys, time, json, argparse, datetime, socket
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_probe import E, load_qwen, Batched, PROBES, EXPECTED_SHA, sha256, stats, load_docs  # noqa: E402

import os
OUT = Path(os.environ.get('SPEED_REPRO_OUT', Path(__file__).resolve().parent.parent / 'results'))


def sync():
    torch.cuda.synchronize()


def gb(x):
    return round(x / 1024 ** 3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_conv', type=int, default=2000)
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--readout_bs', type=int, default=64)
    a = ap.parse_args()
    if a.smoke:
        a.n_conv, a.reps = 40, 3
    name = 'classifier_bench_smoke.json' if a.smoke else 'classifier_bench.json'
    RES = dict(meta=dict(started=datetime.datetime.now().isoformat(timespec='seconds'), host=socket.gethostname(),
                         gpu=torch.cuda.get_device_name(0), torch=torch.__version__, n_conv=a.n_conv, reps=a.reps))

    def save():
        OUT.mkdir(exist_ok=True)
        json.dump(RES, open(OUT / name, 'w'), indent=1, default=float)

    sha = sha256(PROBES / 'best_rnn_model.pth')
    assert sha == EXPECTED_SHA, sha
    probe, _thr, markers = E.load_probe_dir(PROBES)
    probe = probe.cuda().eval()
    nparam = sum(p.numel() for p in probe.parameters())
    RES['classifier'] = dict(sha256=sha, params=nparam, size_fp32_mb=round(4 * nparam / 1e6, 1), n_outputs=len(markers))

    # ---------------- 1. untimed: real read-out windows
    qwen = load_qwen()
    B = Batched(qwen, probe)
    B.set_layers(True)
    docs = load_docs(5, range(1))[:a.n_conv]   # shard 00 = 5,000 conversations
    flat = [t for turns in docs for t in turns]
    Ws, owners, n_tok, t_win = [], [], 0, 0.0
    t0 = time.perf_counter()
    turn_base = 0
    rb = a.readout_bs
    for i in range(0, len(flat), rb):
        R, keep = B.readouts(flat[i:i + rb])
        n_tok += int(keep.sum())
        sync(); tw = time.perf_counter()
        W, own = B.windows(R, keep)
        sync(); t_win += time.perf_counter() - tw
        del R
        if W is not None:
            Ws.append(W.half()); owners.append(own + turn_base)
        turn_base += min(rb, len(flat) - i)
    prep_s = time.perf_counter() - t0
    W16 = torch.cat(Ws); owner = torch.cat(owners); del Ws
    del qwen, B
    import gc; gc.collect(); torch.cuda.empty_cache()
    nw = int(W16.shape[0])
    RES['data'] = dict(n_conversations=len(docs), n_user_turns=len(flat), n_real_tokens=n_tok, n_windows=nw,
                       tokens_per_conv=n_tok / len(docs), windows_per_conv=nw / len(docs),
                       window_shape=list(W16.shape[1:]), prep_s_untimed=prep_s,
                       note='windows = non-overlapping 5-token groups of user-turn tokens (last one zero-padded)')
    print('[data]', RES['data'], flush=True); save()

    # ---------------- 2. timed: classifier alone
    def time_run(X, bs, dtype_ctx, reps):
        with torch.no_grad(), dtype_ctx():
            for j in range(0, min(len(X), 2 * bs), bs):                # warm-up
                torch.sigmoid(probe(X[j:j + bs]))
            sync(); torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(reps):
                sync(); t = time.perf_counter()
                for j in range(0, len(X), bs):
                    torch.sigmoid(probe(X[j:j + bs]))
                sync(); ts.append(time.perf_counter() - t)
        t = np.array(ts)
        m = float(np.median(t))
        return dict(batch_windows=bs, wall_s=stats(t), median_s=m,
                    windows_per_s=nw / m, tokens_per_s=n_tok / m,
                    ns_per_token=1e9 * m / n_tok, us_per_window=1e6 * m / nw,
                    us_per_conv=1e6 * m / len(docs), s_per_100k_conv=m * 100000 / len(docs),
                    peak_alloc_gb=gb(torch.cuda.max_memory_allocated()))

    import contextlib
    variants = {
        'fp32': (lambda: W16.float(), contextlib.nullcontext),
        'fp16_autocast': (lambda: W16, lambda: torch.autocast('cuda', dtype=torch.float16)),
        'bf16_autocast': (lambda: W16.bfloat16(), lambda: torch.autocast('cuda', dtype=torch.bfloat16)),
    }
    sweep = [256, 1024, 4096, 16384, 32768, 65536] if not a.smoke else [256, 1024]
    RES['classifier_only'] = {}
    for vname, (mk, ctx) in variants.items():
        X = mk()
        rows = []
        for bs in sweep:
            try:
                r = time_run(X, bs, ctx, a.reps)
                rows.append(r)
                print(f'[{vname}] bs {bs}: {r["ns_per_token"]:.1f} ns/token, {r["s_per_100k_conv"]:.2f} s/100k conv', flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); rows.append(dict(batch_windows=bs, oom=True)); break
        best = min((r for r in rows if not r.get('oom')), key=lambda r: r['median_s'])
        RES['classifier_only'][vname] = dict(rows=rows, best=best)
        del X; torch.cuda.empty_cache(); save()

    # ---------------- 3. agreement
    with torch.no_grad():
        n_chk = min(nw, 50000)
        P32 = torch.cat([torch.sigmoid(probe(W16[j:j + 8192].float())) for j in range(0, n_chk, 8192)])
        agree = {}
        for vname, dt in [('fp16_autocast', torch.float16), ('bf16_autocast', torch.bfloat16)]:
            with torch.autocast('cuda', dtype=dt):
                P = torch.cat([torch.sigmoid(probe(W16[j:j + 8192].to(dt))).float() for j in range(0, n_chk, 8192)])
            d = (P - P32).abs()
            agree[vname] = dict(n_windows=n_chk, mean_abs_diff=float(d.mean()), max_abs_diff=float(d.max()),
                                window_decision_flips_at_0_5=int(((P >= 0.5) != (P32 >= 0.5)).sum()),
                                decisions_total=int(d.numel()))
        RES['agreement_vs_fp32'] = agree
    print('[agree]', agree, flush=True); save()

    # ---------------- 4. streaming: one window per call
    lat = {}
    with torch.no_grad():
        for vname, X, ctx in [('fp32', W16[:2000].float(), contextlib.nullcontext),
                              ('fp16_autocast', W16[:2000], lambda: torch.autocast('cuda', dtype=torch.float16))]:
            with ctx():
                for j in range(50):
                    torch.sigmoid(probe(X[j:j + 1]))
                ts = []
                for j in range(len(X) if not a.smoke else 200):
                    sync(); t = time.perf_counter(); torch.sigmoid(probe(X[j:j + 1])); sync()
                    ts.append(time.perf_counter() - t)
            t = np.array(ts)
            lat[vname] = dict(n_calls=len(t), latency_ms=stats(1e3 * t),
                              us_per_token_if_one_window_per_5_tokens=1e6 * float(np.median(t)) / 5)
    RES['streaming_batch1'] = lat
    print('[stream]', lat, flush=True); save()

    # ---------------- 5. secondary: our Python windowing + per-turn max
    with torch.no_grad():
        X = W16.float(); sync(); t = time.perf_counter()
        P = torch.cat([torch.sigmoid(probe(X[j:j + 16384])) for j in range(0, nw, 16384)])
        agg = torch.full((len(flat), P.shape[1]), -1.0, device=P.device)
        agg.scatter_reduce_(0, owner.view(-1, 1).expand_as(P), P, reduce='amax')
        sync(); t_agg = time.perf_counter() - t
    RES['secondary'] = dict(python_windowing_s=t_win, python_windowing_s_per_100k_conv=t_win * 100000 / len(docs),
                            classifier_plus_turn_max_s=t_agg,
                            note='windowing here is a per-turn Python loop (unoptimised); on an inference server it is a '
                                 'reshape of activations already in memory. Not part of the classifier headline.')
    RES['meta']['finished'] = datetime.datetime.now().isoformat(timespec='seconds')
    save()
    print('CLASSIFIER BENCH DONE', flush=True)


if __name__ == '__main__':
    main()
