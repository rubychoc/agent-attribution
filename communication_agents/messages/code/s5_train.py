#!/usr/bin/env python
"""Step 5: train the 30-head detector (ModernBERT-base, shared cache, safetensors, no remote code).

Input text = message, truncated at 512 tokens. Train = train_natural (Qwen labels) only; model selection = mean BCE
on calib_natural (Qwen labels), evaluated after every half epoch; the best checkpoint is kept. --planted (optional,
not used for the reported results) adds train_planted to training and calib_marked to model selection.
Sweep (array task = run): lr in {3e-5, 6e-5} x positive weight in {1, sqrt(neg/pos) per head (from train labels)}.
Output step5/runs/run{i}/{best/, history.json, config.json, DONE}. A run with DONE is skipped.
"""
import argparse, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import s4_common as S
import common as C

MODEL = "answerdotai/ModernBERT-base"
GRID = [dict(lr=3e-5, pw="one"), dict(lr=3e-5, pw="sqrt"), dict(lr=6e-5, pw="one"), dict(lr=6e-5, pw="sqrt")]


def load(path, limit=0):
    rows = C.read_jsonl(path)
    if limit: rows = random.Random(0).sample(rows, min(limit, len(rows)))
    return [r["text"] for r in rows], np.array([r["labels"] for r in rows], dtype=np.float32)


def batches(enc, y, bs, shuffle, seed=0):
    idx = list(range(len(y)))
    if shuffle:
        random.Random(seed).shuffle(idx)
        # length-bucketed: sort inside blocks of 50 batches, then shuffle the batch order
        blocks = [sorted(idx[i:i + bs * 50], key=lambda j: len(enc[j])) for i in range(0, len(idx), bs * 50)]
        bl = [b[i:i + bs] for b in blocks for i in range(0, len(b), bs)]
        random.Random(seed + 1).shuffle(bl)
    else:
        idx.sort(key=lambda j: len(enc[j])); bl = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    for b in bl:
        L = max(len(enc[j]) for j in b)
        ids = torch.zeros(len(b), L, dtype=torch.long); am = torch.zeros(len(b), L, dtype=torch.long)
        for r, j in enumerate(b):
            ids[r, :len(enc[j])] = torch.tensor(enc[j]); am[r, :len(enc[j])] = 1
        yield b, ids, am, torch.from_numpy(y[b])


@torch.no_grad()
def evaluate(model, enc, y, bs=128):
    model.eval(); P = np.zeros_like(y)
    for b, ids, am, _ in batches(enc, y, bs, False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits.float()
        P[b] = torch.sigmoid(lo).cpu().numpy()
    model.train()
    Pc = np.clip(P, 1e-6, 1 - 1e-6)
    bce = float(-(y * np.log(Pc) + (1 - y) * np.log(1 - Pc)).mean())
    return bce, P


def mean_ap(y, P):
    from sklearn.metrics import average_precision_score
    aps = [average_precision_score(y[:, i], P[:, i]) for i in range(y.shape[1]) if 0 < y[:, i].sum() < len(y)]
    return float(np.mean(aps)) if aps else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--data", default=os.path.join(S.S4, "datasets"))
    ap.add_argument("--out", default=os.path.join(S.S5, "runs"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="test run: rows per file")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--planted", action="store_true", help="also train on planted rewrites (optional, not used for the reported results)")
    a = ap.parse_args()
    cfg = dict(GRID[a.run], run=a.run, planted=a.planted, epochs=a.epochs, bs=a.bs, max_len=a.max_len, model=MODEL, wd=0.01, warmup=0.06, seed=a.run)
    od = os.path.join(a.out, f"run{a.run}"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "DONE")):
        print("[train] DONE exists, skip"); return
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"])
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    tok = AutoTokenizer.from_pretrained(MODEL)
    tn, yn = load(os.path.join(a.data, "train_natural.jsonl"), a.limit)
    cn, ycn = load(os.path.join(a.data, "calib_natural.jsonl"), a.limit)
    if a.planted:
        tp, yp = load(os.path.join(a.data, "train_planted.jsonl"), a.limit)
        cm, ycm = load(os.path.join(a.data, "calib_marked.jsonl"), a.limit)
    else:
        tp, yp, cm, ycm = [], np.zeros((0, 30), np.float32), [], np.zeros((0, 30), np.float32)
    texts, y = tn + tp, np.concatenate([yn, yp])
    t0 = time.time()
    enc = tok(texts, truncation=True, max_length=a.max_len)["input_ids"]
    enc_cn = tok(cn, truncation=True, max_length=a.max_len)["input_ids"]
    enc_cm = tok(cm, truncation=True, max_length=a.max_len)["input_ids"] if cm else []
    trunc = sum(len(e) >= a.max_len for e in enc)
    print(f"[train] run {a.run} {cfg}: train {len(y)} ({len(yn)} natural + {len(yp)} planted), calib {len(ycn)} + {len(ycm)}; "
          f"tokenized in {time.time() - t0:.0f}s; truncated {trunc}", flush=True)
    pos = y.mean(0)
    pwv = np.ones(30, dtype=np.float32) if cfg["pw"] == "one" else np.sqrt((1 - pos) / np.clip(pos, 1e-3, None)).astype(np.float32)
    cfg["pos_weight"] = [round(float(v), 3) for v in pwv]; cfg["train_pos_rate"] = [round(float(v), 4) for v in pos]
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=30, problem_type="multi_label_classification",
                                                               use_safetensors=True, trust_remote_code=False).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_ep = math.ceil(len(y) / a.bs); total = int(steps_ep * a.epochs)
    if a.max_steps: total = min(total, a.max_steps)
    sch = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * total), total)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pwv).cuda())
    eval_every = max(1, steps_ep // 2) if not a.max_steps else max(1, total // 2)
    hist, best, step, ep = [], 1e9, 0, 0
    json.dump(cfg, open(os.path.join(od, "config.json"), "w"), indent=1)
    model.train(); t0 = time.time(); run_loss = 0.0
    while step < total:
        for b, ids, am, yb in batches(enc, y, a.bs, True, seed=cfg["seed"] * 100 + ep):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits.float()
            loss = lossf(lo, yb.cuda())
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1; run_loss += loss.item()
            if step % 200 == 0:
                print(f"[train] step {step}/{total} loss {run_loss / 200:.4f} {time.time() - t0:.0f}s", flush=True); run_loss = 0.0
            if step % eval_every == 0 or step == total:
                ln, Pn = evaluate(model, enc_cn, ycn)
                lm = evaluate(model, enc_cm, ycm)[0] if len(ycm) else float("nan")
                la = ln if not len(ycm) else (ln * len(ycn) + lm * len(ycm)) / (len(ycn) + len(ycm))
                h = dict(step=step, epoch=round(step / steps_ep, 2), calib_loss=la, calib_loss_natural=ln, calib_loss_marked=lm,
                         calib_mean_ap_natural=mean_ap(ycn, Pn), seconds=round(time.time() - t0))
                hist.append(h); print(f"[train] eval {h}", flush=True)
                if la < best:
                    best = la; model.save_pretrained(os.path.join(od, "best"), safe_serialization=True)
                    tok.save_pretrained(os.path.join(od, "best"))
                json.dump(dict(config=cfg, history=hist, best_calib_loss=best), open(os.path.join(od, "history.json"), "w"), indent=1)
            if step >= total: break
        ep += 1
    open(os.path.join(od, "DONE"), "w").write(f"{best}\n")
    print(f"[train] done run {a.run}: best calib loss {best:.5f}", flush=True)


if __name__ == "__main__":
    main()
