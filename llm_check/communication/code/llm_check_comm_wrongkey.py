#!/usr/bin/env python
"""LLM check after detection, part D: MARKED chats flagged under the WRONG key.
Same data, detector (30-head ModernBERT, Qwen2.5-7B insertion), cutoffs (10%), m (m_main = 5), prompt and judge as
llm_check_comm.py. For the SAME 100 authority copies per mode as part A there (same random draw), take the marked
chats of OTHER authorities (different key) that the detector matches to the copy's key at >= m_main, sample up to
NPER of them per copy, and ask the LLM whether the copy is in that chat. Both modes: plain (chats as planted) and
reword (the attacker rephrased every user message).
Wrong-key FPR after the check = (share of other authorities' marked chats the detector matches) x (share the LLM says yes).
Results: workdir/judgments_wrongkey/chunks, report: results/report_wrongkey.md (--report)."""
import argparse, glob, json, os, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_check_comm as CC
from judge_common import PROMPT, users, fmt, parse, JUDGE

O, P, K = CC.O, CC.P, CC.K
OUT = O / "judgments_wrongkey"; RES = P / "results"; CHUNK = 1000


def build(nA, nper):
    thr = np.nextafter(np.quantile(np.load(O / "scores/clean_shard019.npz")["docmax"], 1.0 - CC.LEVEL, axis=0), np.inf)
    keys = json.load(open(P / "keys/keys_k9.json"))["keys"]; KM = np.zeros((len(keys), 30), bool)
    for i, k in enumerate(keys): KM[i, k] = True
    m_main = json.load(open(O / "judgments/meta.json"))["m_main"]
    items, meta = [], dict(m_main=m_main)
    for mode, kind, seed in (("plain", "seeded", 11), ("reword", "rephrased", 22)):
        S = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(O / f"scores/{kind}_k9_shard*.npz")))]
        F = np.concatenate([z["docmax"] for z in S]) >= thr; KI = np.concatenate([z["key_index"] for z in S]).astype(int)
        sid = np.array([f"k9_{b}" for b in np.concatenate([z["base_ids"] for z in S]).astype(str)])
        r = np.random.default_rng(seed); Ainv = r.choice(len(sid), nA, replace=False)   # = part A's 100 copies
        rs = np.random.default_rng(seed + 100); rate = {}
        for i in Ainv:
            ov = (F & KM[KI[i]]).sum(1); other = KI != KI[i]
            fl = np.nonzero((ov >= m_main) & other)[0]
            rate[sid[i]] = dict(flagged=int(len(fl)), others=int(other.sum()))
            for j in rs.choice(fl, min(nper, len(fl)), replace=False):
                items.append((mode, "D", sid[i], "marked_other", sid[j], int(ov[j])))
        meta[f"D_rate_{mode}"] = rate
    return items, meta


def run(a):
    items, meta = build(a.nA, a.nper)
    (OUT / "chunks").mkdir(parents=True, exist_ok=True); (OUT / "claims").mkdir(exist_ok=True)
    order = list(range(len(items))); random.Random(0).shuffle(order); nch = (len(order) + CHUNK - 1) // CHUNK
    meta.update(n_pairs=len(items), n_chunks=nch)
    t = OUT / f"meta.{os.getpid()}.tmp"; json.dump(meta, open(t, "w")); os.replace(t, OUT / "meta.json")
    print(f"[wk] {len(items):,} pairs, {nch} chunks, m={meta['m_main']}", flush=True)
    planted, logged = CC.texts(); llm = None; jid = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    for c in range(nch):
        if (OUT / f"chunks/chunk_{c:04d}.jsonl").exists(): continue
        try:
            fd = os.open(OUT / f"claims/chunk_{c:04d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, jid.encode()); os.close(fd)
        except FileExistsError:
            continue
        if llm is None:
            from vllm import LLM, SamplingParams
            llm = LLM(model=JUDGE, quantization="bitsandbytes", dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, seed=0)
            tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=80)
        part = [items[o] for o in order[c * CHUNK:(c + 1) * CHUNK]]
        ps = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(
                  c=fmt(users(planted[x[2]])), s=fmt(users((planted if x[0] == "plain" else logged)[x[4]])))}],
                  tokenize=False, add_generation_prompt=True) for x in part]
        outs = llm.generate(ps, sp, use_tqdm=False)
        fn = OUT / f"chunks/chunk_{c:04d}.jsonl"; tmp = fn.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for x, o in zip(part, outs):
                tx = o.outputs[0].text.strip(); j = parse(tx) or {}
                f.write(json.dumps(dict(mode=x[0], part=x[1], inv=x[2], cand_kind=x[3], cand=x[4], overlap=x[5],
                                        verdict=j.get("contains_C"), reason=j.get("reason"), raw=tx), ensure_ascii=False) + "\n")
        os.replace(tmp, fn); print(f"[wk] chunk {c} done ({time.strftime('%H:%M')})", flush=True)
    print(f"[wk] {len(glob.glob(str(OUT / 'chunks/chunk_*.jsonl')))}/{nch} chunks done", flush=True)


def report(a):
    meta = json.load(open(OUT / "meta.json")); m0 = meta["m_main"]
    R = [json.loads(l) for f in sorted(glob.glob(str(OUT / "chunks/chunk_*.jsonl"))) for l in open(f)]
    A = [json.loads(l) for f in sorted(glob.glob(str(O / "judgments/chunks/chunk_*.jsonl"))) for l in open(f)]
    A = [x for x in A if x["part"] == "A"]
    Am = json.load(open(O / "judgments/meta.json"))
    md = [f"# LLM check after detection: false positives on CLEAN chats and on MARKED chats of other authorities",
          f"k=9, m={m0}, ModernBERT detector, 30 semantics, 10% cutoffs, 100 authority copies per case, judge Qwen2.5-72B.", ""]
    for mode, lab in (("plain", "No paraphrasing"), ("reword", "After paraphrasing")):
        a_ = [x for x in A if x["mode"] == mode and x["overlap"] >= m0]; d = [x for x in R if x["mode"] == mode]
        rate = meta[f"D_rate_{mode}"]; fl = sum(v["flagged"] for v in rate.values()); oth = sum(v["others"] for v in rate.values())
        nA = sum(Am[f"A_flagged_{mode}"].values()); det_c = nA / (100 * Am["n_clean"])
        ya = sum(x["verdict"] == "yes" for x in a_); yd = sum(x["verdict"] == "yes" for x in d)
        md += [f"## {lab}",
               f"- Unmarked (clean) chats: detector FPR {det_c * 100:.3f}% ({nA:,} wrongly flagged, all checked); LLM said yes to {ya}; "
               f"FPR after the check {det_c * ya / max(len(a_), 1) * 100:.6f}%",
               f"- Marked chats of OTHER authorities: detector FPR {fl / oth * 100:.2f}% ({fl:,} wrongly flagged of {oth:,}); "
               f"checked a random {len(d):,} of them; LLM said yes to {yd}; FPR after the check {fl / oth * yd / max(len(d), 1) * 100:.5f}%"
               + (f" (95% upper bound {fl / oth * 3 / len(d) * 100:.5f}%)" if yd == 0 and d else ""), ""]
    md += ["Every 'yes' on another authority's chat:"] + [f"- {x['mode']} copy {x['inv']} vs {x['cand']} (overlap {x['overlap']}): {x['reason']}" for x in R if x["verdict"] == "yes"]
    open(RES / "report_wrongkey.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nA", type=int, default=100); ap.add_argument("--nper", type=int, default=200)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(); report(a) if a.report else run(a)
