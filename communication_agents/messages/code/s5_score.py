#!/usr/bin/env python
"""Step 5/6: score any message file with the chosen detector.

Model: --model PATH, or (default) the best sweep run = lowest best_calib_loss among step5/runs/run*/ with DONE
(the choice is written to step5/best_run.json). Input: any jsonl with 'text' (and 'id'), e.g. a split file
(data/splits/test_unmarked.jsonl) or a step-4 dataset. Output: <out>.npz with ids (str) and probs (n x 30, float32,
universe order). Skips if the output exists (use --force to recompute).
  python s5_score.py --input D/step4/datasets/calib_natural.jsonl --out D/step5/scores/calib_natural
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import common as C
import s4_common as S


def pick_best(runs_dir):
    best = None
    for d in sorted(glob.glob(os.path.join(runs_dir, "run*"))):
        if not os.path.exists(os.path.join(d, "DONE")): continue
        h = json.load(open(os.path.join(d, "history.json")))
        if best is None or h["best_calib_loss"] < best[1]: best = (d, h["best_calib_loss"], h["config"])
    if best is None: raise SystemExit("no finished run")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+")
    ap.add_argument("--out", required=True, nargs="+")
    ap.add_argument("--model", default=None)
    ap.add_argument("--runs", default=os.path.join(S.S5, "runs"))
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    assert len(a.input) == len(a.out)
    mp = a.model
    if mp is None:
        d, loss, cfg = pick_best(a.runs); mp = os.path.join(d, "best")
        json.dump(dict(run_dir=d, best_calib_loss=loss, config=cfg), open(os.path.join(os.path.dirname(a.runs.rstrip("/")), "best_run.json"), "w"), indent=1)
        print(f"[score] best run {d} calib loss {loss:.5f}", flush=True)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(mp)
    model = AutoModelForSequenceClassification.from_pretrained(mp, use_safetensors=True, trust_remote_code=False).cuda().eval()
    for inp, out in zip(a.input, a.out):
        if os.path.exists(out + ".npz") and not a.force:
            print(f"[score] exists {out}.npz, skip"); continue
        rows = C.read_jsonl(inp)
        enc = tok([r["text"] for r in rows], truncation=True, max_length=a.max_len)["input_ids"]
        order = sorted(range(len(rows)), key=lambda i: len(enc[i])); P = np.zeros((len(rows), 30), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(order), a.bs):
                b = order[i:i + a.bs]; L = max(len(enc[j]) for j in b)
                ids = torch.zeros(len(b), L, dtype=torch.long); am = torch.zeros(len(b), L, dtype=torch.long)
                for r, j in enumerate(b): ids[r, :len(enc[j])] = torch.tensor(enc[j]); am[r, :len(enc[j])] = 1
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    P[b] = torch.sigmoid(model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits.float()).cpu().numpy()
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out + ".npz", ids=np.array([str(r.get("id", i)) for i, r in enumerate(rows)]), probs=P, model=mp)
        print(f"[score] {inp}: {len(rows)} -> {out}.npz", flush=True)


if __name__ == "__main__":
    main()
