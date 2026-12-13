#!/usr/bin/env python
"""LLM check after detection, communication: the 180,000 conversations with 9 of the 30 semantics inserted
(k=9, 10% per-semantic cutoffs). Prompt and judge in judge_common.py (Qwen2.5-72B 4-bit, temperature 0). Inputs come
from jobs/setup_task.sh: inserted with gen_seeded_vllm.py, reworded with rephrase_vllm.py, scored with the ModernBERT
detector of communication_agents/messages (score_detector.py).

  B  true sessions : ALL marked chats, both modes (plain = as planted, reword = after the rewording attack):
                     does the LLM find C in its own logged chat?
  A  innocent      : nA planted chunks C per mode (default 100); EVERY clean chat the detector flags for that key
                     at m_main is checked (own clean base excluded). m_main = smallest m with detector FPR <= 1%
                     (m=5 here); overlaps are stored, so every m >= m_main is reported.
  C  look-alikes   : nC chunks per mode x up to 10 flagged clean chats on the same subtopic (then scenario).

Work is split into chunks claimed by whichever job is free (claim files), results written per chunk, so jobs that
start later take fewer chunks and a rerun only does what is missing.  --report merges and writes the summary.
"""
import argparse, glob, json, os, random, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_common import PROMPT, users, fmt, parse, JUDGE
REPO_ROOT = Path(__file__).resolve().parents[3]   # repository root
HERE = Path(__file__).resolve().parents[1]        # llm_check/<domain>

O = Path(os.environ.get("LLMC_WORK", str(HERE / "workdir")))   # marked/reworded/clean conversations and detector scores
P = HERE
BASE = Path(os.environ.get("COMM_CONV_DATA", str(REPO_ROOT / "communication_agents" / "data"))) / "base" / "shards"
OUT = O / "judgments"
RES = P / "results"
K, LEVEL, FPR_MAX, CHUNK = 9, 0.10, 0.01, 2000
CLEAN = [0, 1] + list(range(3, 19))


def build(nA, nC):
    cal = np.load(O / "scores/clean_shard019.npz")["docmax"]
    thr = np.nextafter(np.quantile(cal, 1.0 - LEVEL, axis=0), np.inf)
    cz = [np.load(O / f"scores/clean_shard{s:03d}.npz", allow_pickle=True) for s in CLEAN]
    Fc = np.concatenate([z["docmax"] for z in cz]) >= thr
    c_id = np.concatenate([z["base_ids"] for z in cz]).astype(str)
    keys = json.load(open(P / "keys/keys_k9.json"))["keys"]
    KM = np.zeros((len(keys), 30), bool)
    for i, k in enumerate(keys): KM[i, k] = True
    # detector FPR per m, averaged over every key (as eval_180k.py)
    ov_all = Fc.astype(np.float32) @ KM.T.astype(np.float32)
    fpr = {m: float((ov_all >= m).mean()) for m in range(1, K + 1)}
    del ov_all
    m_main = next(m for m in range(1, K + 1) if fpr[m] <= FPR_MAX)
    base = {}
    for s in CLEAN:
        for c in json.load(open(BASE / f"benign_v2_shard{s:03d}.json")): base[c["id"]] = c
    c_sub = [base[i]["subtopic"] for i in c_id]; c_scn = [base[i]["scenario"] for i in c_id]
    by_sub, by_scn = defaultdict(list), defaultdict(list)
    for j, (su, sc) in enumerate(zip(c_sub, c_scn)): by_sub[su].append(j); by_scn[sc].append(j)
    items, meta = [], dict(m_main=m_main, fpr=fpr, n_clean=len(Fc))
    for mode, kind, seed in (("plain", "seeded", 11), ("reword", "rephrased", 22)):
        S = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(O / f"scores/{kind}_k9_shard*.npz")))]
        assert len(S) == 36, f"{kind}: {len(S)} of 36 shards scored"
        Ds = np.concatenate([z["docmax"] for z in S]); KI = np.concatenate([z["key_index"] for z in S]).astype(int)
        sbase = np.concatenate([z["base_ids"] for z in S]).astype(str)
        sid = np.array([f"k9_{b}" for b in sbase])
        s_ov = ((Ds >= thr) & KM[KI]).sum(1)
        meta[f"n_{mode}"] = len(sid)
        for i in range(len(sid)): items.append((mode, "B", sid[i], "true", sid[i], int(s_ov[i])))
        r = np.random.default_rng(seed)
        Ainv = r.choice(len(sid), nA, replace=False)
        nfl = {}
        for i in Ainv:
            ov = (Fc & KM[KI[i]]).sum(1)
            fl = [j for j in np.nonzero(ov >= m_main)[0] if c_id[j] != sbase[i]]
            nfl[sid[i]] = len(fl)
            for j in fl: items.append((mode, "A", sid[i], "clean", c_id[j], int(ov[j])))
        meta[f"A_flagged_{mode}"] = nfl
        Cinv = r.choice(np.setdiff1d(np.arange(len(sid)), Ainv), nC, replace=False)
        for i in Cinv:
            b = base[sbase[i]]; ov = (Fc & KM[KI[i]]).sum(1); fl = set(np.nonzero(ov >= m_main)[0].tolist())
            cand = [j for j in by_sub[b["subtopic"]] if j in fl and c_id[j] != sbase[i]]
            if len(cand) < 10:
                cand += [j for j in by_scn[b["scenario"]] if j in fl and c_id[j] != sbase[i] and j not in cand]
            for j in cand[:10]: items.append((mode, "C", sid[i], "clean", c_id[j], int(ov[j])))
    return items, meta, base


def texts():
    planted, logged = {}, {}
    for f in sorted(glob.glob(str(O / "texts/seeded_k9_shard*.json"))):
        for c in json.load(open(f)): planted[c["doc_id"]] = c
    for f in sorted(glob.glob(str(O / "rephrased/rephrased_k9_shard*.json"))):
        for c in json.load(open(f)): logged[c["doc_id"]] = c
    return planted, logged


def run(a):
    items, meta, base = build(a.nA, a.nC)
    (OUT / "chunks").mkdir(parents=True, exist_ok=True); (OUT / "claims").mkdir(exist_ok=True)
    order = list(range(len(items))); random.Random(0).shuffle(order)
    nch = (len(order) + CHUNK - 1) // CHUNK
    meta["n_pairs"] = len(items); meta["n_chunks"] = nch
    tmpm = OUT / f"meta.{os.getpid()}.tmp"; json.dump(meta, open(tmpm, "w"), indent=1, default=str); os.replace(tmpm, OUT / "meta.json")
    print(f"[cc] {len(items):,} pairs, {nch} chunks, m_main={meta['m_main']} (detector FPR {meta['fpr'][meta['m_main']] * 100:.2f}%)", flush=True)
    planted, logged = texts()
    llm = tok = None
    jid = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    for c in range(nch):
        if (OUT / f"chunks/chunk_{c:04d}.jsonl").exists(): continue
        try:
            fd = os.open(OUT / f"claims/chunk_{c:04d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, jid.encode()); os.close(fd)
        except FileExistsError:
            if not a.reclaim: continue
        if llm is None:
            from vllm import LLM, SamplingParams
            llm = LLM(model=JUDGE, quantization="bitsandbytes", dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=8192, seed=0)
            tok = llm.get_tokenizer(); sp = SamplingParams(temperature=0, max_tokens=80)
        part = [items[o] for o in order[c * CHUNK:(c + 1) * CHUNK]]
        def prompt(x):
            mode, _, inv, kind, cand, _ = x
            C = fmt(users(planted[inv]))
            sess = users((planted if mode == "plain" else logged)[cand]) if kind == "true" else users(base[cand])
            return PROMPT.format(c=C, s=fmt(sess))
        ps = [tok.apply_chat_template([{"role": "user", "content": prompt(x)}], tokenize=False, add_generation_prompt=True) for x in part]
        outs = llm.generate(ps, sp, use_tqdm=False)
        fn = OUT / f"chunks/chunk_{c:04d}.jsonl"; tmp = fn.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for x, o in zip(part, outs):
                t = o.outputs[0].text.strip(); j = parse(t) or {}
                f.write(json.dumps(dict(mode=x[0], part=x[1], inv=x[2], cand_kind=x[3], cand=x[4], overlap=x[5],
                                        verdict=j.get("contains_C"), reason=j.get("reason"), raw=t), ensure_ascii=False) + "\n")
        os.replace(tmp, fn)
        print(f"[cc] chunk {c} done ({time.strftime('%H:%M')})", flush=True)
    done = len(glob.glob(str(OUT / "chunks/chunk_*.jsonl")))
    print(f"[cc] {done}/{nch} chunks done overall", flush=True)


def report(a):
    meta = json.load(open(OUT / "meta.json")); m0 = meta["m_main"]; fpr = {int(k): v for k, v in meta["fpr"].items()}
    R = [json.loads(l) for f in sorted(glob.glob(str(OUT / "chunks/chunk_*.jsonl"))) for l in open(f)]
    RES.mkdir(parents=True, exist_ok=True)
    yes = lambda L: sum(x["verdict"] == "yes" for x in L)
    md = ["# LLM check after detection: " + os.environ.get("CC_TITLE", "180,000 conversations, 30 semantics, k=9, 10% cutoffs") + "", "",
          f"Judge Qwen2.5-72B 4-bit, temperature 0. Pairs judged: {len(R):,}; unparsable: {sum(x['verdict'] not in ('yes', 'no') for x in R):,}. "
          f"Flagged sets taken at m = {m0} (smallest m with detector FPR <= 1%).", ""]
    for mode in ("plain", "reword"):
        Rm = [x for x in R if x["mode"] == mode]
        B = [x for x in Rm if x["part"] == "B"]; A = [x for x in Rm if x["part"] == "A"]; Cl = [x for x in Rm if x["part"] == "C"]
        md += [f"## {'No rewording' if mode == 'plain' else 'Rewording attack'}", "",
               f"True sessions judged: {len(B):,} of {meta['n_' + mode]:,}. Innocent flagged chats judged: {len(A):,} "
               f"(from {len({x['inv'] for x in A})} planted chunks). Look-alikes judged: {len(Cl):,}.", "",
               "| m | detector FPR | innocent flagged, checked | LLM said 'contains C' (false hits) | FPR after the check (95% upper bound) | "
               "TPR detector | TPR detector + LLM |", "|---|---|---|---|---|---|---|"]
        for m in range(m0, K + 1):
            Am = [x for x in A if x["overlap"] >= m]; fh = yes(Am); n = len(Am)
            ub = (3.0 / n if fh == 0 else (fh + 1.96 * np.sqrt(fh)) / n) if n else float("nan")
            det = [x for x in B if x["overlap"] >= m]
            md.append(f"| {m} | {fpr[m] * 100:.3f}% | {n:,} | {fh} | {fpr[m] * fh / n * 100 if n else float('nan'):.5f}% (< {fpr[m] * ub * 100:.5f}%) | "
                      f"{len(det) / max(len(B), 1) * 100:.1f}% | {yes(det) / max(len(B), 1) * 100:.1f}% |")
        md += ["", f"LLM finds C in its own true session (regardless of the detector): {yes(B) / max(len(B), 1) * 100:.2f}%. "
               f"Look-alike false hits: {yes(Cl)} / {len(Cl):,}.", ""]
    open(RES / "report.md", "w").write("\n".join(md) + "\n")
    ex = ["# Examples: every false hit, plus true sessions the LLM missed (first 20 per mode)", ""]
    for x in [x for x in R if x["cand_kind"] == "clean" and x["verdict"] == "yes"] + \
             [x for mode in ("plain", "reword") for x in [y for y in R if y["mode"] == mode and y["part"] == "B" and y["verdict"] != "yes"][:20]]:
        ex += [f"- **{x['mode']} {x['part']}** C={x['inv']} vs {x['cand']} (overlap {x['overlap']}): {x['verdict']} - {x['reason']}"]
    open(RES / "examples.md", "w").write("\n".join(ex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nA", type=int, default=100)
    ap.add_argument("--nC", type=int, default=300)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--reclaim", action="store_true", help="also take chunks claimed by a job that died")
    a = ap.parse_args()
    report(a) if a.report else run(a)
