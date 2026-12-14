#!/usr/bin/env python3
"""Rebuttal timing for the paper's web semantic detector (USENIX Sec '27 #614).

Detector: the 28-label ModernBERT-base checkpoint behind the paper's web results
(models/modernBERT_semantic_detector/best_model.pt, sha256 573649a9...). Every page
is tokenized whole, split into evenly sized chunks of <= 8192 tokens, the first 6
chunks are kept, each is encoded, and per-label gated attention pools the chunk
embeddings (web_agents/semantic_canaries/model.py, imported unchanged).

Configurations, timed on the same pages and the same chunks (one change at a time):
  paper              the repo's code as is: sdpa, fp32 weights, bf16 autocast,
                     one page per forward pass (score_docs.py default, --max-group 1)
  fa2_single         FlashAttention-2 backbone (unpadded, 128-token sliding windows
                     in local layers), fp32 weights, bf16 autocast, one page per pass
  fa2_packed_<B>     as fa2_single, pages packed in arrival order up to B tokens
  fa2_packed_bf16    as the largest packed budget, weights cast to bf16

Every configuration first makes one full untimed pass over the timing pages (so
torch.compile, which ModernBERT turns on by itself, has compiled every shape),
then --reps timed passes; the median is reported with the spread. Timers start
after tokenization and stop after the scores are on the CPU (score_group ends with
.cpu(), which synchronizes). Tokenization is timed separately on the CPU.

ms_per_page is inverse throughput (amortized), not latency. Per-token rates divide
by tokens actually encoded (padding excluded, after the 6-chunk cap).

Accuracy check: every configuration also scores 500 marked pages (k=7, the paper's
panel (a) data) and the timing pages; scores are compared with the paper path at the
paper's per-label thresholds, and for marked pages also by the m-of-G decision
(at least m of the page's ground-truth canaries fire) for m = 1..7.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "web_agents" / "semantic_canaries"))
import labels as L          # noqa: E402
import model as M           # noqa: E402
from score_docs import doc_html, read_records, score_group  # noqa: E402

EXPECTED_SHA = "573649a92ffebb04f82c937b4c6cb7c9436745818153be64068f0bc22fa028d4"
OUT = Path(os.environ.get("OUT", "results"))
RES = {"errors": []}
NAME = "web_bench.json"


def sync():
    torch.cuda.synchronize()


def gb(x):
    return round(x / 1024 ** 3, 3)


def save():
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (NAME + ".tmp")
    tmp.write_text(json.dumps(RES, indent=1, default=float))
    tmp.replace(OUT / NAME)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def chunk(tokenizer, text):
    """model.chunk_document (same two lines), plus the untruncated length."""
    ids = tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"]
    chunks = M.chunk_evenly(ids, M.DEFAULT_CHUNK_TOKENS)[: M.DEFAULT_MAX_CHUNKS]
    return (chunks, [[1] * len(c) for c in chunks]), len(ids)


def build(attn, bf16_weights, device):
    if attn == "sdpa" and not bf16_weights:
        m = M.load(device)                                   # the repo's loader, unchanged
    else:
        from transformers import ModernBertModel
        m = M.TopicalDetector()
        m.backbone = ModernBertModel.from_pretrained(L.MODEL_NAME, attn_implementation=attn)
        m.load_state_dict(torch.load(L.CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
        m = m.to(device).eval()
        if bf16_weights:
            m = m.to(torch.bfloat16)
    assert m.backbone.config._attn_implementation == attn
    return m


def groups_for(chunked, budget):
    """None -> one page per pass. Else consecutive pages while their tokens fit
    `budget`; a page larger than the budget gets a pass of its own."""
    if budget is None:
        return [[i] for i in range(len(chunked))]
    groups, cur, cur_tok = [], [], 0
    for i, (ids, _) in enumerate(chunked):
        n = sum(len(x) for x in ids)
        if cur and cur_tok + n > budget:
            groups.append(cur); cur, cur_tok = [], 0
        cur.append(i); cur_tok += n
    if cur:
        groups.append(cur)
    return groups


def score(model, device, chunked, pad_id, groups, per_group_times=False):
    out = np.zeros((len(chunked), len(L.LABELS)), dtype=np.float32)
    times = []
    sync(); t0 = time.perf_counter()
    for g in groups:
        t = time.perf_counter()
        out[g] = score_group(model, device, [chunked[i] for i in g], M.DEFAULT_CHUNK_EMBED, pad_id)
        if per_group_times:
            times.append(time.perf_counter() - t)
    sync()
    return time.perf_counter() - t0, out, times


def batch_stats(chunked, groups):
    tok = [sum(sum(len(x) for x in chunked[i][0]) for i in g) for g in groups]
    padded = [sum(len(chunked[i][0]) for i in g) * max(len(x) for i in g for x in chunked[i][0]) for g in groups]
    return dict(n_passes=len(groups), max_tokens_per_pass=max(tok), mean_tokens_per_pass=float(np.mean(tok)),
                max_padded_positions_per_pass=max(padded),
                passes_over_budget_single_page=None)


def rates(wall, n_pages, n_tok):
    return dict(wall_s=wall, ms_per_page_amortized=1e3 * wall / n_pages, pages_per_s=n_pages / wall,
                ns_per_token=1e9 * wall / n_tok, us_per_token=1e6 * wall / n_tok, tokens_per_s=n_tok / wall,
                gpu_s_per_million_pages=1e6 * wall / n_pages)


def label_flips(ref, new, thr):
    a, b = ref >= thr, new >= thr
    return dict(decisions=int(a.size), flipped=int((a != b).sum()), frac=float((a != b).mean()),
                pages_with_any_flip=int((a != b).any(1).sum()))


def agreement(ref, new, gt=None):
    assert np.isfinite(new).all(), "non-finite scores"
    d = np.abs(ref - new)
    row = dict(max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
               frac_scores_diff_gt_0_01=float((d > 0.01).mean()))
    for fpr in (0.1, 0.01):
        thr = np.array(L.thresholds(fpr), dtype=np.float32)       # SystemExit if missing: fail loudly
        row[f"label_flips_fpr_{fpr}"] = label_flips(ref, new, thr)
        if gt is not None:
            hit_ref = ((ref >= thr) & gt).sum(1)
            hit_new = ((new >= thr) & gt).sum(1)
            row[f"m_of_G_fpr_{fpr}"] = {
                str(m): dict(tp_ref=int((hit_ref >= m).sum()), tp_new=int((hit_new >= m).sum()),
                             pages_changed=int(((hit_ref >= m) != (hit_new >= m)).sum()))
                for m in range(1, 8)}
    return row


def main():
    global NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="unmarked pages, timed")
    ap.add_argument("--pos", type=Path, required=True, help="marked k=7 pages, accuracy check only")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-pos", type=int, default=500)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--budgets", type=int, nargs="+", default=[32768, 131072, 262144])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.n_pos, a.reps, a.budgets = 24, 16, 2, [32768]
        NAME = "web_bench_smoke.json"
    device = torch.device("cuda")

    import transformers
    from transformers import AutoConfig, AutoTokenizer
    RES["meta"] = dict(started=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
                       gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                       gpu_total_gb=gb(torch.cuda.get_device_properties(0).total_memory),
                       torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                       python=platform.python_version(), argv=sys.argv, cpu_count=os.cpu_count(),
                       chunk_tokens=M.DEFAULT_CHUNK_TOKENS, max_chunks=M.DEFAULT_MAX_CHUNKS,
                       reference_compile=AutoConfig.from_pretrained(L.MODEL_NAME).reference_compile,
                       data_sha256=sha256(a.data), pos_sha256=sha256(a.pos),
                       data_source="first 2000 lines of web_agents/datasets/semantic_canaries/corpus/chunk_000000.jsonl.gz "
                                   "(Common Crawl negative corpus)",
                       pos_source="first 500 of web_agents/datasets/semantic_canaries/k_semantics/7_semantics.json.gz (k=7 marked pages)")
    try:
        import flash_attn
        RES["meta"]["flash_attn"] = flash_attn.__version__
    except Exception as e:  # noqa: BLE001
        RES["meta"]["flash_attn"] = repr(e)
    try:
        RES["meta"]["nvidia_smi"] = __import__("subprocess").run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        RES["meta"]["nvidia_smi"] = repr(e)
    sha = sha256(L.CHECKPOINT)
    assert sha == EXPECTED_SHA, f"wrong checkpoint {sha}"
    RES["meta"]["checkpoint_sha256"] = sha
    print(json.dumps(RES["meta"], indent=1), flush=True)

    tok = AutoTokenizer.from_pretrained(L.MODEL_NAME)
    pad_id = tok.pad_token_id
    records = read_records([a.data], a.n)
    pos = read_records([a.pos], a.n_pos)
    assert len(records) == a.n and len(pos) == a.n_pos

    # --- tokenization (CPU, one process) ---
    t0 = time.perf_counter()
    pairs = [chunk(tok, doc_html(r) or " ") for r in records]
    t_tok = time.perf_counter() - t0
    chunked = [p[0] for p in pairs]
    full = np.array([p[1] for p in pairs])
    enc = np.array([sum(len(x) for x in ids) for ids, _ in chunked])
    nch = np.array([len(ids) for ids, _ in chunked])
    n_tok = int(enc.sum())
    pos_chunked = [chunk(tok, doc_html(r) or " ")[0] for r in pos]
    gt = np.array(L.masks([r["semantics"] for r in pos]), dtype=np.uint32)
    gt = ((gt[:, None] >> np.arange(len(L.LABELS))) & 1).astype(bool)
    q = lambda x: {p: float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90, 99)}
    RES["data"] = dict(n_pages=len(records), html_chars_mean=float(np.mean([len(doc_html(r)) for r in records])),
                       tokens_full_total=int(full.sum()), tokens_encoded_total=n_tok,
                       tokens_full_quantiles=q(full), tokens_encoded_quantiles=q(enc),
                       frac_tokens_dropped_by_6_chunk_cap=float(1 - n_tok / full.sum()),
                       frac_pages_truncated=float((full > enc).mean()),
                       chunks_per_page={int(k): int(v) for k, v in zip(*np.unique(nch, return_counts=True))},
                       tokenize_cpu_s=t_tok, tokenize_ms_per_page=1e3 * t_tok / len(records),
                       tokenize_ns_per_token=1e9 * t_tok / full.sum(),
                       n_pos=len(pos), pos_tokens_mean=float(np.mean([sum(len(x) for x in c[0]) for c in pos_chunked])))
    print("[data]", json.dumps(RES["data"]), flush=True); save()

    configs = [("paper", "sdpa", False, None)] + [("fa2_single", "flash_attention_2", False, None)] + \
              [(f"fa2_packed_{b}", "flash_attention_2", False, b) for b in a.budgets] + \
              [("fa2_packed_bf16", "flash_attention_2", True, max(a.budgets))]
    RES["configs"] = {}
    ref_neg = ref_pos = None
    model, model_key = None, None
    for name, attn, bf16w, budget in configs:
        try:
            if model_key != (attn, bf16w):
                del model; torch.cuda.empty_cache()
                model, model_key = build(attn, bf16w, device), (attn, bf16w)
            groups = groups_for(chunked, budget)
            score(model, device, chunked, pad_id, groups)                    # full untimed warm-up pass
            torch.cuda.reset_peak_memory_stats()
            reps, s, per = [], None, []
            for r in range(a.reps):
                w, s, per = score(model, device, chunked, pad_id, groups, per_group_times=(budget is None))
                reps.append(w)
            row = dict(attention=attn, bf16_weights=bf16w, token_budget=budget, reps_s=reps,
                       rep_spread=float((max(reps) - min(reps)) / np.median(reps)),
                       **rates(float(np.median(reps)), len(records), n_tok),
                       peak_gb=gb(torch.cuda.max_memory_allocated()), **batch_stats(chunked, groups))
            row["passes_over_budget_single_page"] = None if budget is None else int(sum(
                1 for g in groups if len(g) == 1 and enc[g[0]] > budget))
            if budget is None:                                               # cost by page size
                per = np.array(per)
                row["by_chunks"] = {int(c): dict(pages=int((nch == c).sum()),
                                                 ns_per_token=float(1e9 * per[nch == c].sum() / enc[nch == c].sum()),
                                                 ms_per_page=float(1e3 * per[nch == c].mean()))
                                    for c in np.unique(nch)}
            _, s_pos, _ = score(model, device, pos_chunked, pad_id, groups_for(pos_chunked, budget))
            if name == "paper":
                ref_neg, ref_pos = s, s_pos
            else:
                row["speedup_vs_paper"] = RES["configs"]["paper"]["wall_s"] / row["wall_s"]
                row["agreement_unmarked"] = agreement(ref_neg, s)
                row["agreement_marked_k7"] = agreement(ref_pos, s_pos, gt)
            RES["configs"][name] = row
            print(f"[{name}]", json.dumps({k: v for k, v in row.items() if k != "by_chunks"}), flush=True)
        except Exception as e:  # noqa: BLE001
            RES["errors"].append(dict(config=name, error=repr(e)))
            print(f"[{name}] FAILED {e!r}", flush=True)
            torch.cuda.empty_cache()
        save()

    RES["status"] = "complete" if not RES["errors"] else "partial"
    RES["meta"]["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    save()
    print(f"WEB BENCH {RES['status'].upper()}", flush=True)
    sys.exit(0 if not RES["errors"] else 1)


if __name__ == "__main__":
    main()
