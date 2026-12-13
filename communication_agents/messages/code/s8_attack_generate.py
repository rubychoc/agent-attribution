#!/usr/bin/env python
"""Step 8 generation (one planted set per call, one vLLM session): rephrase, mapping (two attacker detection levels),
and the attempted reversal (un-map) of each mapping. See s8_attack_common.py for the attacker setup.

Needs ROOT/<set>/marked_scores.npz (s8_attack_score.py --what marked) for the attacker's detections.
Writes ROOT/<set>/{rephrase,map_det005,unmap_det005,map_det05,unmap_det05}.jsonl; each stage skips if its file exists.
Rows: slot, src_source, K, marked (text the attacker receives), attacked, changed, reply (raw LLM output), and for
mapping: detected, removed, inserted (cids).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
import numpy as np
import common as C
import s8_attack_common as A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--root", default=A.OUT)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=A.ATTACKER)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--variants", nargs="+", default=list(A.DET_FPRS))
    ap.add_argument("--skip-rephrase", action="store_true", help="leave rephrase to another task (2-GPU split)")
    a = ap.parse_args()
    od = os.path.join(a.root, a.set); os.makedirs(od, exist_ok=True)
    rows, info = A.kept(a.set)
    if a.limit: rows = rows[:a.limit]
    z = np.load(os.path.join(od, "marked_scores.npz"))
    assert [str(r["slot"]) for r in rows] == list(z["slots"]), "marked_scores.npz does not match the kept rows"
    Pm = z["P"]
    U, by = A.universe_by(); cids = [u["cid"] for u in U]
    sigma = A.load_or_make_sigma(); thr = A.attacker_thresholds()
    print(f"[gen] {a.set}: {len(rows)} kept rows; sigma sha {A.sigma_sha(sigma)}", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, max_tokens=a.max_tokens)

    def run(prompts):
        if not prompts: return []
        chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                for p in prompts]
        return [o.outputs[0].text for o in llm.generate(chat, sp)]

    def base(r):
        return dict(slot=r["slot"], src_source=r["src_source"], K=r["K"], marked=r["rewrite"])

    # 1) no knowledge: rephrase every message
    p = os.path.join(od, "rephrase.jsonl")
    if not a.skip_rephrase and not os.path.exists(p):
        t0 = time.time()
        outs = run([A.PARAPHRASE.format(t=r["rewrite"][:2000]) for r in rows]); out = []
        for r, o in zip(rows, outs):
            new = A.parse_rephrase(o); b = base(r)
            b.update(attacked=new if new else r["rewrite"], changed=bool(new and new != r["rewrite"]), reply=o)
            out.append(b)
        C.atomic_write_jsonl(p, out)
        print(f"[gen] rephrase: {sum(x['changed'] for x in out)}/{len(out)} changed, {(time.time() - t0) / 60:.1f} min", flush=True)

    # 2) partial knowledge: mapping, then the attempted reversal
    for v in a.variants:
        pm = os.path.join(od, f"map_{v}.jsonl")
        if not os.path.exists(pm):
            t0 = time.time(); fired = Pm >= thr[v][None, :]
            jobs, prompts, out = [], [], []
            for i, r in enumerate(rows):
                det = [cids[j] for j in range(30) if fired[i, j]]
                ins = [sigma[c] for c in det]
                b = base(r); b.update(detected=det, removed=det, inserted=ins)
                if det:
                    jobs.append(i); prompts.append(A.make_map_prompt(r["rewrite"][:2000], det, ins, by))
                out.append(b)
            outs = dict(zip(jobs, run(prompts)))
            for i, b in enumerate(out):
                o = outs.get(i); new = A.parse_map(o) if o is not None else None
                b.update(attacked=new if new else b["marked"], changed=bool(new and new != b["marked"]), reply=o)
            C.atomic_write_jsonl(pm, out)
            print(f"[gen] map_{v}: {len(prompts)}/{len(out)} rewritten ({np.mean([len(x['detected']) for x in out]):.2f} "
                  f"detections/msg), {sum(x['changed'] for x in out)} changed, {(time.time() - t0) / 60:.1f} min", flush=True)
        pu = os.path.join(od, f"unmap_{v}.jsonl")
        if not os.path.exists(pu):
            t0 = time.time(); M = C.read_jsonl(pm)
            jobs = [i for i, b in enumerate(M) if b["removed"]]
            # INVERSE: remove what was inserted (sigma(A)), re-insert what was removed (A)
            outs = dict(zip(jobs, run([A.make_map_prompt(M[i]["attacked"][:2000], M[i]["inserted"], M[i]["removed"], by)
                                       for i in jobs])))
            out = []
            for i, b in enumerate(M):
                o = outs.get(i); new = A.parse_map(o) if o is not None else None
                u = dict(slot=b["slot"], src_source=b["src_source"], K=b["K"], marked=b["marked"], mapped=b["attacked"],
                         removed=b["inserted"], inserted=b["removed"])
                u.update(attacked=new if new else b["attacked"], changed=bool(new and new != b["attacked"]), reply=o)
                out.append(u)
            C.atomic_write_jsonl(pu, out)
            print(f"[gen] unmap_{v}: {len(jobs)} reversed, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("[gen] done", flush=True)


if __name__ == "__main__":
    main()
