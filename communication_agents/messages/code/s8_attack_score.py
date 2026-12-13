#!/usr/bin/env python
"""Step 8 scoring (GPU): ModernBERT detector (step-5 best run) probabilities and bge-large-en-v1.5 embeddings.

--what marked   : the kept marked texts -> ROOT/<set>/marked_scores.npz (P, slots, E_marked); needed by s8_attack_generate.
--what attacked : every ROOT/<set>/<stage>.jsonl -> ROOT/<set>/<stage>_scores.npz (P, slots, E) (skips existing).
Embeddings: bge-large-en-v1.5 (BGE_MODEL: Hugging Face ID or local path), safetensors, plain transformers, CLS pooling
+ L2 norm.
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import common as C
import s8_attack_common as A
from s7_detector import score as detector_score

BGE = os.environ.get("BGE_MODEL", "BAAI/bge-large-en-v1.5")


def embed(texts, dev, bs=64):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(BGE)
    m = AutoModel.from_pretrained(BGE, use_safetensors=True, trust_remote_code=False).to(dev).eval()
    E = np.zeros((len(texts), m.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.no_grad():
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            enc = tok([texts[j] for j in b], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                h = m(**enc).last_hidden_state[:, 0].float()
            E[b] = torch.nn.functional.normalize(h, dim=-1).cpu().numpy()
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--root", default=A.OUT)
    ap.add_argument("--what", choices=["marked", "attacked"], required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mp = os.path.join(A.D, "step5", "runs", os.path.basename(json.load(open(os.path.join(A.D, "step5/best_run.json")))["run_dir"]), "best")
    od = os.path.join(a.root, a.set); os.makedirs(od, exist_ok=True)
    if a.what == "marked":
        p = os.path.join(od, "marked_scores.npz")
        rows, info = A.kept(a.set)
        if a.limit: rows = rows[:a.limit]
        slots = np.array([str(r["slot"]) for r in rows])
        if os.path.exists(p) and list(np.load(p)["slots"]) == list(slots):
            print("[score] marked exists", flush=True); return
        texts = [r["rewrite"] for r in rows]
        P = detector_score(texts, mp, dev); E = embed(texts, dev)
        np.savez(p, P=P, E=E, slots=slots, model=mp)
        # consistency with the preview cache (same detector, same kept rows)
        pc = os.path.join(A.D, "step7_detector", f"{a.set}_scores.npz")
        if os.path.exists(pc):
            z = np.load(pc); n = min(len(P), len(z["Pm"]))
            if list(z["ids"][:n]) == list(slots[:n]):
                print(f"[score] max |P - preview Pm| = {np.abs(P[:n] - z['Pm'][:n]).max():.4f}", flush=True)
        json.dump(info, open(os.path.join(od, "kept_info.json"), "w"))
        print(f"[score] marked {len(P)} -> {p}", flush=True); return
    for f in sorted(glob.glob(os.path.join(od, "*.jsonl"))):
        st = os.path.basename(f)[:-6]; p = os.path.join(od, f"{st}_scores.npz")
        if os.path.exists(p): continue
        R = C.read_jsonl(f); texts = [r["attacked"] for r in R]
        P = detector_score(texts, mp, dev); E = embed(texts, dev)
        np.savez(p, P=P, E=E, slots=np.array([str(r["slot"]) for r in R]), model=mp)
        print(f"[score] {st}: {len(P)} -> {p}", flush=True)


if __name__ == "__main__":
    main()
