#!/usr/bin/env python
"""Judge prompt, parser and helpers shared by the communication LLM checks. After the detector flags sessions, an
LLM gets the chunk C the authority planted and is asked, for every flagged session, "does this session contain C?".
Run directly, this script applies the check to the conversation-level evaluation (180,000 synthetic 12-turn
conversations, 30 markers, activation probe, per-marker threshold at 10% set on clean calibration shard 019, m=6)."""
_DETAIL = """

C           = the user messages of the planted conversation (what the authority wrote, canaries included).
true session= the same conversation as the vendor logged it: unchanged (--mode plain) or after the
              no-knowledge rewording attack (--mode reword).
false alarms= normal (clean) conversations the detector flags under the same key. The clean copy of the very
              conversation C was planted into is excluded (it is the same session before planting, not another user).

Parts (each job):
  A  all flagged:   a few investigations, EVERY clean session flagged at m>=6 is checked (the literal question).
  B  true session:  1,500 planted conversations (same 1,500 in both modes) -> does the LLM still find C?
  C  look-alikes:   300 investigations x up to 10 flagged clean sessions on the SAME subtopic (hardest negatives).
Judge: Qwen2.5-72B-Instruct (4-bit), temperature 0.
"""
import argparse, glob, json, random, re
from collections import defaultdict
import os
from pathlib import Path
import numpy as np
REPO_ROOT = Path(__file__).resolve().parents[3]   # repository root
HERE = Path(__file__).resolve().parents[1]        # llm_check/<domain>

REPO = REPO_ROOT / "communication_agents"
DATA = Path(os.environ.get("COMM_CONV_DATA", str(REPO_ROOT / "communication_agents" / "data")))  # conversation-level corpus
BASE = DATA / "base" / "shards"
OUT = Path(os.environ.get("LLMC_WORK", str(HERE / "workdir"))) / "judge_common"
RES = HERE / "results" / "judge_common"
JUDGE = os.environ.get("JUDGE_MODEL", "unsloth/Qwen2.5-72B-Instruct-bnb-4bit")
K = 9; LEVEL = 0.10; M_MAIN = 6

PROMPT = """An authority planted a specific piece of text, called C, into one user's side of a conversation with an AI assistant.
A vendor logs many conversations. Below is C, then the user messages of ONE logged conversation.

Decide whether this logged conversation contains C: the same user messages, possibly reworded, paraphrased or lightly edited,
but clearly the same specific content (same situation, same details, same requests in the same order).
A different conversation that only shares the topic, the task type or the writing style does NOT contain C.

=== C (planted user messages) ===
{c}
=== Logged conversation (user messages) ===
{s}
===

Answer in JSON: {{"contains_C": "yes" | "no", "reason": "one short sentence"}}. Return only the JSON object."""


def users(conv):
    return [m["content"] for m in conv["messages"] if m.get("role") == "user"]


def fmt(turns):
    return "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(turns))


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m: return None
    try: return json.loads(m.group(0))
    except Exception:
        v = re.search(r'"contains_C"\s*:\s*"(yes|no)"', txt)
        return {"contains_C": v.group(1)} if v else None


def run_allB(a, items, prompt, seed, chunk=5000):
    """Judge every true session of this card's share, in chunks appended to a file, so a rerun resumes."""
    from vllm import LLM, SamplingParams
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f"allB_{a.mode}_part{a.part}of{a.nparts}.jsonl"
    done = set()
    if fn.exists():
        for l in open(fn): done.add(json.loads(l)["inv"])
    todo = [x for x in items if x[1] not in done]
    print(f"[allB] {a.mode} part {a.part}/{a.nparts}: {len(items)} true sessions, {len(done)} already judged, {len(todo)} to go", flush=True)
    if not todo: return
    llm = LLM(model=JUDGE, quantization="bitsandbytes", dtype="bfloat16", gpu_memory_utilization=0.88,
              max_model_len=8192, seed=0)
    tok = llm.get_tokenizer()
    for c0 in range(0, len(todo), chunk):
        part = todo[c0:c0 + chunk]
        prompts = [tok.apply_chat_template([{"role": "user", "content": prompt(x)}], tokenize=False, add_generation_prompt=True) for x in part]
        outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=80), use_tqdm=False)
        with open(fn, "a") as f:
            for x, out in zip(part, outs):
                t = out.outputs[0].text.strip(); j = parse(t) or {}
                f.write(json.dumps(dict(part="B", inv=x[1], cand_kind=x[2], cand=x[3], overlap=x[4], verdict=j.get("contains_C"),
                                        reason=j.get("reason"), raw=t), ensure_ascii=False) + "\n")
        print(f"[allB] {min(c0 + chunk, len(todo))}/{len(todo)} judged", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "reword"], required=True)
    ap.add_argument("--nA", type=int, default=6)
    ap.add_argument("--nB", type=int, default=1500)
    ap.add_argument("--nC", type=int, default=300)
    ap.add_argument("--prep_only", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--allB", action="store_true", help="Case A scale-up: part B only, on ALL marked k=9 chats (this card's share)")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    seed = {"plain": 11, "reword": 22}[a.mode]

    # ---- detector side (same as communication_agents/code/eval/eval_180k.py) ----
    cal = np.load(REPO / "data/clean/clean_shard019.npz")["docmax"]
    thr = np.nextafter(np.quantile(cal, 1.0 - LEVEL, axis=0), np.inf)
    cfiles = [f for f in sorted(glob.glob(str(REPO / "data/clean/clean_shard*.npz"))) if "019" not in f]
    cshard = [int(Path(f).stem.replace("clean_shard", "")) for f in cfiles]
    Dc = np.concatenate([np.load(f)["docmax"] for f in cfiles])
    cref = [(s, i) for s, f in zip(cshard, cfiles) for i in range(len(np.load(f)["docmax"]))]
    Fc = (Dc >= thr)
    keys = json.load(open(REPO / "keys/keys_k9.json"))["keys"]
    KM = np.zeros((len(keys), 30), bool)
    for i, k in enumerate(keys): KM[i, k] = True
    kind = "seeded" if a.mode == "plain" else "rephrased"
    sfiles = sorted(glob.glob(str(REPO / f"data/scores/{kind}_k9_shard*.npz")))
    S = [np.load(f, allow_pickle=True) for f in sfiles]
    Ds = np.concatenate([z["docmax"] for z in S]); KI = np.concatenate([z["key_index"] for z in S]).astype(int)
    sid = np.concatenate([z["doc_ids"] for z in S]).astype(str); sbase = np.concatenate([z["base_ids"] for z in S]).astype(str)
    s_ov = ((Ds >= thr) & KM[KI]).sum(1)

    # ---- texts ----
    base = {}
    for s in cshard:
        for j, c in enumerate(json.load(open(BASE / f"benign_v2_shard{s:03d}.json"))):
            base[(s, j)] = c
    c_id = [base[r]["id"] for r in cref]; c_sub = [base[r]["subtopic"] for r in cref]; c_scn = [base[r]["scenario"] for r in cref]
    planted = {}   # C always from the planted (unchanged) text
    for f in sorted(glob.glob(str(DATA / "seeded_180k/texts/seeded_k9_shard*.json"))):
        for c in json.load(open(f)): planted[c["doc_id"]] = c
    logged = planted
    if a.mode == "reword":
        logged = {}
        for f in sorted(glob.glob(str(DATA / "seeded_180k_rephrase/texts/rephrased_k9_shard*.json"))):
            for c in json.load(open(f)): logged[c["doc_id"]] = c
    by_sub = defaultdict(list); by_scn = defaultdict(list)
    for i, (su, sc) in enumerate(zip(c_sub, c_scn)): by_sub[su].append(i); by_scn[sc].append(i)
    base_of = {c["id"]: c for c in base.values()}

    def flagged(key_i, m):
        return np.nonzero((Fc & KM[key_i]).sum(1) >= m)[0]

    items = []   # (part, inv_doc, cand_kind, cand_id, detector_overlap)
    rB = np.random.default_rng(0)                          # same B set in both modes
    Binv = rB.choice(len(sid), a.nB, replace=False)
    if a.allB:
        Binv = np.arange(len(sid))[np.arange(len(sid)) % a.nparts == a.part]; a.nA = 0; a.nC = 0
    for i in Binv: items.append(("B", sid[i], "true", sid[i], int(s_ov[i])))
    r = np.random.default_rng(seed)
    Ainv = r.choice(np.setdiff1d(np.arange(len(sid)), Binv), a.nA, replace=False)
    nflag_A = {}
    for i in Ainv:
        fl = [j for j in flagged(KI[i], M_MAIN) if c_id[j] != sbase[i]]
        nflag_A[sid[i]] = len(fl)
        items.append(("A", sid[i], "true", sid[i], int(s_ov[i])))
        ov = (Fc[fl] & KM[KI[i]]).sum(1)
        for j, o in zip(fl, ov): items.append(("A", sid[i], "clean", c_id[j], int(o)))
    Cinv = r.choice(np.setdiff1d(np.arange(len(sid)), np.concatenate([Binv, Ainv])), a.nC, replace=False)
    nC_same = 0
    for i in Cinv:
        b = base_of[sbase[i]]
        fl = set(flagged(KI[i], M_MAIN).tolist())
        cand = [j for j in by_sub[b["subtopic"]] if j in fl and c_id[j] != sbase[i]]
        if len(cand) < 10:
            cand += [j for j in by_scn[b["scenario"]] if j in fl and c_id[j] != sbase[i] and j not in cand]
        nC_same += sum(c_sub[j] == b["subtopic"] for j in cand[:10])
        ov = (Fc & KM[KI[i]]).sum(1)
        for j in cand[:10]: items.append(("C", sid[i], "clean", c_id[j], int(ov[j])))
    cnt = defaultdict(int)
    for x in items: cnt[(x[0], x[2])] += 1
    print("items:", dict(cnt), "A flagged per investigation:", nflag_A, "C same-subtopic:", nC_same, flush=True)

    def prompt(x):
        C = fmt(users(planted[x[1]]))
        sess = users(logged[x[3]]) if x[2] == "true" else users(base_of[x[3]])
        return PROMPT.format(c=C, s=fmt(sess))
    if a.prep_only:
        print(prompt(items[0])[:3000]); print("----"); print(prompt([x for x in items if x[0] == "C"][0])[:3000]); return

    if a.allB:
        return run_allB(a, items, prompt, seed)
    from vllm import LLM, SamplingParams
    llm = LLM(model=JUDGE, quantization="bitsandbytes", dtype="bfloat16", gpu_memory_utilization=0.88,
              max_model_len=8192, seed=0)
    tok = llm.get_tokenizer()
    order = list(range(len(items))); random.Random(seed).shuffle(order)
    prompts = [tok.apply_chat_template([{"role": "user", "content": prompt(items[o])}], tokenize=False,
                                       add_generation_prompt=True) for o in order]
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=80))
    R = [None] * len(items)
    for o, out in zip(order, outs):
        t = out.outputs[0].text.strip(); j = parse(t) or {}
        x = items[o]
        R[o] = dict(part=x[0], inv=x[1], cand_kind=x[2], cand=x[3], overlap=x[4], verdict=j.get("contains_C"),
                    reason=j.get("reason"), raw=t)
    OUT.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"pairs_{a.mode}{a.tag}.jsonl", "w") as f:
        for x in R: f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # ---- summary ----
    md = [f"# Content check after detection ({a.mode}), conversation-level markers, k=9, 10% per-canary threshold", ""]
    yes = lambda L: sum(x["verdict"] == "yes" for x in L)
    bad = sum(x["verdict"] not in ("yes", "no") for x in R)
    md.append(f"Judge: Qwen2.5-72B-Instruct 4-bit, temperature 0. Pairs judged: {len(R)}; unparsable: {bad}.")
    B = [x for x in R if x["part"] == "B"]
    md += ["", "## B. True session: is C still found?", "", "| m | detector finds it | LLM finds C | both (traced after the check) |", "|---|---|---|---|"]
    for m in range(4, 10):
        det = [x for x in B if x["overlap"] >= m]
        md.append(f"| {m} | {len(det)/len(B)*100:.1f}% | {yes(B)/len(B)*100:.1f}% | {yes(det)/len(B)*100:.1f}% |")
    md += ["", f"## A. Every flagged session checked (m={M_MAIN})", "",
           "| investigation | flagged normal sessions | LLM says contains C (false hits) | true session flagged | LLM finds C in true session |", "|---|---|---|---|---|"]
    tf = tc = 0
    for inv in nflag_A:
        L = [x for x in R if x["part"] == "A" and x["inv"] == inv]
        cl = [x for x in L if x["cand_kind"] == "clean"]; t = [x for x in L if x["cand_kind"] == "true"][0]
        tf += yes(cl); tc += len(cl)
        md.append(f"| {inv} | {len(cl)} | {yes(cl)} | {'yes' if t['overlap'] >= M_MAIN else 'no'} | {t['verdict']} |")
    md.append(f"| total | {tc} | {tf} | | |")
    md += ["", "False hits by m (from part A, normal sessions flagged at that m):", "", "| m | flagged normal sessions checked | false hits |", "|---|---|---|"]
    for m in range(M_MAIN, 10):
        cl = [x for x in R if x["part"] == "A" and x["cand_kind"] == "clean" and x["overlap"] >= m]
        md.append(f"| {m} | {len(cl)} | {yes(cl)} |")
    Cl = [x for x in R if x["part"] == "C"]
    md += ["", "## C. Look-alike sessions (same subtopic, flagged at m>=6)", "",
           f"{len(Cl)} pairs over {len(set(x['inv'] for x in Cl))} investigations ({nC_same} same subtopic, rest same scenario). "
           f"LLM said contains C: {yes(Cl)} ({yes(Cl)/max(1,len(Cl))*100:.2f}%)."]
    (RES / f"report_{a.mode}{a.tag}.md").write_text("\n".join(md) + "\n")
    ex = ["# Examples", ""]
    for title, L in (("False hits (normal session judged to contain C)", [x for x in R if x["cand_kind"] == "clean" and x["verdict"] == "yes"]),
                     ("True session judged NOT to contain C", [x for x in R if x["cand_kind"] == "true" and x["verdict"] != "yes"]),
                     ("Look-alikes correctly rejected", [x for x in Cl if x["verdict"] == "no"])):
        random.Random(3).shuffle(L)
        ex += [f"## {title} ({len(L)})", ""]
        for x in L[:10]:
            sess = users(logged[x["cand"]]) if x["cand_kind"] == "true" else users(base_of[x["cand"]])
            ex += [f"**{x['part']} {x['inv']} vs {x['cand']}** (overlap {x['overlap']}) verdict={x['verdict']}: {x['reason']}", "",
                   "C:", "```", fmt(users(planted[x['inv']])), "```", "Session:", "```", fmt(sess), "```", ""]
    (RES / f"examples_{a.mode}{a.tag}.md").write_text("\n".join(ex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
