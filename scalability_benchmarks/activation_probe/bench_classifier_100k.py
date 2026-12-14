#!/usr/bin/env python3
"""Rebuttal timing -- CLASSIFIER ONLY on the same 100,000 seeded k=5 conversations as the full run
(shards 00-19). Activations for 100k conversations (~330 GB) do not fit on one GPU, so we go in chunks
of --chunk conversations: Qwen produces the read-out windows (UNTIMED), then the classifier alone is
timed on that chunk with inputs already on the GPU. Classifier times are summed over chunks.

Timed settings per chunk (median of --reps):
  best  : fp16 autocast, batch 4096 windows (best case from classifier_bench.json)
  paper : fp32, batch 16384 windows
"""
import sys, time, json, argparse, datetime, socket, contextlib, gc
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_probe import E, load_qwen, Batched, PROBES, EXPECTED_SHA, sha256, load_docs  # noqa: E402

import os
OUT = Path(os.environ.get('SPEED_REPRO_OUT', Path(__file__).resolve().parent.parent / 'results'))


def sync():
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_conv', type=int, default=100000)
    ap.add_argument('--chunk', type=int, default=2000)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke:
        a.n_conv, a.chunk, a.reps = 60, 30, 2
    name = 'classifier_100k_smoke.json' if a.smoke else 'classifier_100k.json'
    RES = dict(meta=dict(started=datetime.datetime.now().isoformat(timespec='seconds'), host=socket.gethostname(),
                         gpu=torch.cuda.get_device_name(0), torch=torch.__version__, n_conv=a.n_conv, chunk=a.chunk,
                         reps=a.reps, data='seeded k=5 shards 00-19 (same 100k as the full-pipeline run)'),
               chunks=[])

    def save():
        OUT.mkdir(exist_ok=True)
        json.dump(RES, open(OUT / name, 'w'), indent=1, default=float)

    assert sha256(PROBES / 'best_rnn_model.pth') == EXPECTED_SHA
    probe, _thr, markers = E.load_probe_dir(PROBES)
    probe = probe.cuda().eval()
    B = Batched(load_qwen(), probe)
    B.set_layers(True)
    docs = load_docs(5, range(20))[:a.n_conv]
    assert len(docs) == a.n_conv, len(docs)

    settings = {'best_fp16_bs4096': (4096, lambda W: W, lambda: torch.autocast('cuda', dtype=torch.float16)),
                'paper_fp32_bs16384': (16384, lambda W: W.float(), contextlib.nullcontext)}

    def timed(X, bs, ctx):
        with torch.no_grad(), ctx():
            for j in range(0, min(len(X), 2 * bs), bs):
                torch.sigmoid(probe(X[j:j + bs]))
            ts = []
            for _ in range(a.reps):
                sync(); t = time.perf_counter()
                for j in range(0, len(X), bs):
                    torch.sigmoid(probe(X[j:j + bs]))
                sync(); ts.append(time.perf_counter() - t)
        return float(np.median(ts)), [float(x) for x in ts]

    t_start = time.perf_counter()
    for c0 in range(0, len(docs), a.chunk):
        cd = docs[c0:c0 + a.chunk]
        flat = [t for turns in cd for t in turns]
        Ws, n_tok = [], 0
        t0 = time.perf_counter()
        for i in range(0, len(flat), 64):
            R, keep = B.readouts(flat[i:i + 64])
            n_tok += int(keep.sum())
            W, _ = B.windows(R, keep)
            del R
            if W is not None:
                Ws.append(W.half())
        W16 = torch.cat(Ws); del Ws
        prep = time.perf_counter() - t0
        row = dict(chunk_start=c0, n_conv=len(cd), n_turns=len(flat), n_tokens=n_tok, n_windows=int(W16.shape[0]),
                   prep_untimed_s=prep)
        for sname, (bs, mk, ctx) in settings.items():
            X = mk(W16)
            med, ts = timed(X, bs, ctx)
            row[sname] = dict(median_s=med, reps_s=ts)
            del X
        del W16; gc.collect(); torch.cuda.empty_cache()
        RES['chunks'].append(row)
        done = c0 + len(cd)
        print(f'[chunk] {done:,}/{len(docs):,} convs  best {row["best_fp16_bs4096"]["median_s"]*1e3:.1f} ms  '
              f'paper {row["paper_fp32_bs16384"]["median_s"]*1e3:.1f} ms  (prep {prep:.0f} s)', flush=True)
        save()

    ch = RES['chunks']
    tok = sum(r['n_tokens'] for r in ch); nwin = sum(r['n_windows'] for r in ch); nconv = sum(r['n_conv'] for r in ch)
    tot = {}
    for sname in settings:
        s = sum(r[sname]['median_s'] for r in ch)
        per_chunk_ns = [1e9 * r[sname]['median_s'] / r['n_tokens'] for r in ch]
        tot[sname] = dict(classifier_s_total=s, ns_per_token=1e9 * s / tok, us_per_token=1e6 * s / tok,
                          us_per_conv=1e6 * s / nconv, conv_per_s=nconv / s, tokens_per_s=tok / s,
                          ns_per_token_across_chunks=dict(min=min(per_chunk_ns), median=float(np.median(per_chunk_ns)),
                                                          max=max(per_chunk_ns)))
    RES['total'] = dict(n_conversations=nconv, n_user_turns=sum(r['n_turns'] for r in ch), n_tokens=tok, n_windows=nwin,
                        tokens_per_conv=tok / nconv, wall_incl_untimed_prep_s=time.perf_counter() - t_start, **tot)
    RES['meta']['finished'] = datetime.datetime.now().isoformat(timespec='seconds')
    save()
    print('[total]', json.dumps(RES['total'], default=float), flush=True)
    print('CLASSIFIER 100K DONE', flush=True)


if __name__ == '__main__':
    main()
