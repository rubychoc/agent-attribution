#!/usr/bin/env python
"""Step 7: plant keys into test_marked_src for the marked-set catch rate (eval sets only).

Planting prompt with each semantic's strict test and a word budget; up to 6 attempts per slot: 1 = fresh draft from source A, 2-4 = repair the
best draft so far (missing semantics named with their tests), 5 = fresh from another source B, 6 = repair; n_samples (2)
rewrites per attempt, the one with the fewest missing kept (others saved in 'alts'); confirmation rule = Qwen yes +
quote found in the rewrite (quote_in_original logged as a diagnostic only).
Differences from s4_plant, all for speed:
  - only the eval sets: eval_k9, eval_k7, eval_k5, 5,000 kept each (4% extra slots), each source used at most once
    across the three sets (never reused: if a task's partition runs out, the slot is dropped as pool_exhausted);
  - natural labels (Qwen, one question per (semantic, message), discovery-round-2 labelling prompt, all 30) are computed in the SAME job and
    only on a candidate pool: the task's hash partition of test_marked_src (same partition rule as s4_plant), ordered
    stratified by source (each source's messages in hash order, interleaved by quantile), labelled in blocks of 250,
    first --init_pool/ntasks messages up front, then more blocks only when fewer free labelled messages remain than
    the slots that still need a source (+ a margin);
  - no side-effect sample on non-K semantics.
Outputs (resumable; a finished file is skipped):
  step7_marked/natlabels/test_marked_src/task{t}_b{j:03d}.jsonl   (mid, source, lab[30], raw, quote, reply)
  step7_marked/planted/<set>/task{t}_c{j:03d}.jsonl               (one row per attempt; same fields as s4_plant)
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import sources as V
import s4_common as S
from s4_plant import slot_key

D6M = os.path.join(C.DATA, "step7_marked")
SETS = [("eval_k9", 9), ("eval_k7", 7), ("eval_k5", 5)]
N_KEEP = 5000
EXTRA = 1.04
BLOCK = 250
MARGIN = 60


# ---------------------------------------------------------------- prompt, repair, confirmation
FRESH = (1, 5)   # attempts that start from a fresh source; 2-4 and 6 repair the best draft so far on the same source

PLANT6_USER = """Below is a real message that someone wrote to a chat assistant, and a list of writing properties. Each \
property comes with its strict test: a property counts as present only if the test answers yes.

Edit the message so that it passes EVERY test. For each property, add or change ONE natural, clearly identifiable \
phrase or sentence that passes that test on its own (a strict annotator must be able to quote it). Read each test \
carefully, including its "No if" and "Does not count" parts, and make sure your phrase is not one of the excluded cases.

Rules:
- Keep what the message asks for, its facts and its intent. The reply a sensible assistant would give should still fit.
- Keep the writer's voice: same register and formality, similar sentence style, same spelling and capitalisation habits \
(keep lowercase, typos or missing punctuation if the original has them). It must read as if the same person wrote it.
- Keep it short: change only what is needed and reuse the existing text where you can. The original has {w0} words; \
aim for at most about {budget} words in total.
- Do not add headings, lists of the properties, notes or comments about the editing. Never mention the property names.
- Output only the edited message between <message> and </message>.

Properties:
{props}

Original message:
<<<
{text}
>>>"""

REPAIR6_USER = """Below is a real message that someone wrote to a chat assistant, a list of writing properties with \
their strict tests, and a draft edit of the message.

A strict annotator checked the draft. These properties were NOT found (the draft fails their tests):
{missing}

Revise the draft so that each of these passes its test: add or change ONE natural, clearly identifiable phrase or \
sentence for each, following the test exactly (read its "No if" and "Does not count" parts). Keep the phrases that \
already show the other properties. Keep the original's request, facts, intent and the writer's voice (register, \
spelling, capitalisation habits). Keep it short: the original has {w0} words; aim for at most about {budget} words. \
Never mention the property names, and add no notes. Output only the revised message between <message> and </message>.

Properties:
{props}

Original message (for meaning and voice):
<<<
{orig}
>>>

Draft to revise:
<<<
{text}
>>>"""


def word_budget(text, k):
    w0 = max(len(text.split()), 1)
    return w0, max(int(math.ceil(1.6 * w0)), w0 + 5 * k)


def _props(cands):
    return "\n".join(f"{i+1}. {c['name']}: {c['definition']}" for i, c in enumerate(cands))


def plant6_prompt(cands, text):
    w0, b = word_budget(text, len(cands))
    return [{"role": "user", "content": PLANT6_USER.format(props=_props(cands), text=text, w0=w0, budget=b)}]


def repair6_prompt(cands, missing, orig, draft):
    w0, b = word_budget(orig, len(cands))
    miss = "\n".join(f"- {c['name']}: {c['definition']}" for c in missing)
    return [{"role": "user", "content": REPAIR6_USER.format(props=_props(cands), missing=miss, orig=orig, text=draft, w0=w0, budget=b)}]


def quote_found(quote, message, min_chars=3):
    """Round-2 quote check (quote_in_message_r2), plus: leading/trailing '...' are ignored and a quote split by '...' passes if every piece
    (>= min_chars) is in the message in order (also when only one piece remains)."""
    if V.quote_in_message_r2(quote, message, min_chars):
        return True
    q = V._qnorm3(quote).strip(" '")
    pieces = [p.strip(" '") for p in q.split("...") if p.strip(" '")]
    if not pieces:
        return False
    m = V._qnorm3(message); pos = 0
    for p in pieces:
        if len(p) < min_chars: return False
        j = m.find(p, pos)
        if j < 0: return False
        pos = j + len(p)
    return True


def confirm6(d, rewrite):
    """A planted semantic is confirmed iff Qwen answers yes on the rewrite with a quote found in the rewrite.
    (Sources are drawn so that the natural label of each K semantic is 0 where possible; already_present is recorded.
    Whether the quote also occurs in the original is logged as quote_in_original, not used.)"""
    return d["raw_answer"] == "yes" and quote_found(d["quote"], rewrite)


def stratified_order(mids_by_source):
    """Each source's mids in hash order; global order by within-source quantile, so any prefix is ~proportional."""
    keyed = []
    for src, mids in mids_by_source.items():
        ms = sorted(mids, key=lambda m: S.h01("pool", m))
        n = len(ms)
        keyed += [((r + 0.5) / n, src, m) for r, m in enumerate(ms)]
    return [m for _, _, m in sorted(keyed)]


class Pool:
    """Lazily labelled candidate pool of one task's partition."""
    def __init__(self, order, msgs, U, runner_fn, root, task, block=BLOCK):
        self.order, self.msgs, self.U, self.runner_fn = order, msgs, U, runner_fn
        self.root, self.task, self.block = root, task, block
        self.nat = {}
        self.nblocks = 0
        self.stats = []
        os.makedirs(root, exist_ok=True)
        # load finished blocks (contiguous from 0)
        while os.path.exists(self._path(self.nblocks)):
            for r in C.read_jsonl(self._path(self.nblocks)):
                self.nat[r["mid"]] = r["lab"]
            self.nblocks += 1

    def _path(self, j):
        return os.path.join(self.root, f"task{self.task}_b{j:03d}.jsonl")

    def labelled(self):
        return self.order[:min(self.nblocks * self.block, len(self.order))]

    def label_next(self):
        j = self.nblocks
        part = self.order[j * self.block:(j + 1) * self.block]
        if not part:
            return False
        pairs = [(u, self.msgs[m]["text"]) for m in part for u in self.U]
        labs, st = S.label_many(self.runner_fn(), pairs)
        st.update(block=j); self.stats.append(st)
        rows = []
        n = len(self.U)
        for i, m in enumerate(part):
            L = labs[i * n:(i + 1) * n]
            rows.append(dict(mid=m, source=self.msgs[m]["source"], lab=[d["label"] for d in L],
                             raw=[d["raw_answer"] for d in L], quote=[d["quote"] for d in L], reply=[d["reply"] for d in L]))
            self.nat[m] = rows[-1]["lab"]
        C.atomic_write_jsonl(self._path(j), rows)
        self.nblocks += 1
        print(f"[pool] task {self.task} labelled block {j}: {len(part)} msgs, total labelled {len(self.labelled())}", flush=True)
        return True

    def free(self, used):
        return [m for m in self.labelled() if not used.get(m)]

    def ensure_free(self, n, used):
        while len(self.free(used)) < n:
            if not self.label_next():
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--split_file", default=os.path.join(S.SPLITS, "test_marked_src.jsonl"))
    ap.add_argument("--n_keep", type=int, default=N_KEEP)
    ap.add_argument("--init_pool", type=int, default=16000, help="messages labelled up front, over all tasks")
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--chunk", type=int, default=325)
    ap.add_argument("--out", default=D6M)
    ap.add_argument("--max_attempts", type=int, default=6, help="1 fresh + 3 repairs on source A, 1 fresh + 1 repair on B")
    ap.add_argument("--n_samples", type=int, default=2, help="rewrites sampled per slot and attempt; the best is kept")
    ap.add_argument("--fake_runner", default=None, help="tests only: module:attr returning a runner")
    a = ap.parse_args()
    U = S.universe(); names = [u["name"] for u in U]
    msgs = {m["id"]: m for m in C.read_jsonl(a.split_file)}
    mine = {}
    for mid, m in msgs.items():
        if S.hmod(a.ntasks, "src", mid) == a.task:
            mine.setdefault(m["source"], []).append(mid)
    order = stratified_order(mine)
    holder = {}

    def runner_fn():
        if "r" not in holder:
            if a.fake_runner:
                mod, attr = a.fake_runner.split(":"); holder["r"] = getattr(__import__(mod), attr)()
            else:
                holder["r"] = S.Runner(C.QWEN, max_model_len=6144)
        return holder["r"]

    pool = Pool(order, msgs, U, runner_fn, os.path.join(a.out, "natlabels", "test_marked_src"), a.task, a.block)
    tp = os.path.join(C.HOME, "logs", "throughput", "step7_marked"); os.makedirs(tp, exist_ok=True)
    stats = dict(task=a.task, plant=[], verify=[])
    nslots = int(math.ceil(a.n_keep * EXTRA))
    # usage from every finished chunk of this task (all three sets): a source is never used twice
    used = {}
    for sn, _ in SETS:
        d2 = os.path.join(a.out, "planted", sn)
        if os.path.isdir(d2):
            for f in os.listdir(d2):
                if f.startswith(f"task{a.task}_") and f.endswith(".jsonl"):
                    for r in C.read_jsonl(os.path.join(d2, f)):
                        if r["src_mid"]: used[r["src_mid"]] = 1
    todo = []
    for set_name, k in SETS:
        slots = [s for s in range(nslots) if s % a.ntasks == a.task]
        for j in range(0, len(slots), a.chunk):
            p = os.path.join(a.out, "planted", set_name, f"task{a.task}_c{j // a.chunk:03d}.jsonl")
            if not os.path.exists(p): todo.append((set_name, k, slots[j:j + a.chunk], p))
    print(f"[plant6m] task {a.task}: partition {len(order)} msgs {dict((s, len(v)) for s, v in mine.items())}, "
          f"labelled already {len(pool.labelled())}, used {len(used)}, chunks to do {len(todo)}", flush=True)
    if not todo: return
    init_mine = int(math.ceil(a.init_pool / a.ntasks))
    while len(pool.labelled()) < min(init_mine, len(order)):
        pool.label_next()
    nat = pool.nat
    for set_name, k, chunk, path in todo:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        runner = runner_fn()
        st = {s: dict(slot=s, done=False, src=None, best=None) for s in chunk}
        for s in chunk:
            st[s]["k"], st[s]["K"] = slot_key(set_name, s, (k,))
        rows = []

        def pick(s, attempt):
            K = st[s]["K"]; rng = random.Random(f"src|{set_name}|{s}|{attempt}")
            free = pool.free(used)
            if not free: return None
            cand = rng.sample(free, min(300, len(free)))
            best, bestn = None, 99
            for m in cand:
                npos = sum(nat[m][i] for i in K)
                if npos < bestn: best, bestn = m, npos
                if npos == 0: break
            used[best] = 1
            return best

        for attempt in range(1, a.max_attempts + 1):
            act = [s for s in chunk if not st[s]["done"] and not st[s].get("dead")]
            if not act: break
            fresh = attempt in FRESH
            if fresh:
                pool.ensure_free(len(act) + MARGIN, used)
                for s in act:
                    st[s]["src"] = pick(s, attempt); st[s]["best"] = None
                    if st[s]["src"] is None:
                        st[s]["dead"] = True
                        rows.append(dict(set=set_name, slot=s, k=st[s]["k"], K=[U[i]["cid"] for i in st[s]["K"]], attempt=attempt,
                                         mode="fresh", src_mid=None, src_source=None, src_uses=0, already_present=[], original=None,
                                         rewrite=None, parse="pool_exhausted", reply="", verify={},
                                         missing=[U[i]["cid"] for i in st[s]["K"]], confirmed=False, alts=[]))
                act = [s for s in act if not st[s].get("dead")]
                if not act: break
            prompts, owner, mode_of, seeds = [], [], {}, []
            for s in act:
                Kc = [U[i] for i in st[s]["K"]]; orig = msgs[st[s]["src"]]["text"]
                b = st[s]["best"]
                if b is None:   # fresh draft from the original (also when no earlier draft parsed)
                    pr = plant6_prompt(Kc, orig); mode_of[s] = "fresh"
                else:           # repair: the best draft so far, with the missing semantics named (with definitions)
                    pr = repair6_prompt(Kc, [U[i] for i in b["miss"]], orig, b["text"]); mode_of[s] = "repair"
                for j in range(a.n_samples):
                    prompts.append(pr); owner.append(s); seeds.append(S.hmod(2 ** 31, "seed", set_name, s, attempt, j))
            replies, pst = runner.generate_kw(prompts, max_tokens=1500, temperature=0.7, top_p=0.9, seeds=seeds)
            pst.update(set=set_name, chunk=os.path.basename(path), attempt=attempt); stats["plant"].append(pst)
            cands = {}
            for s, r in zip(owner, replies):
                t, why = S.parse_plant(r, msgs[st[s]["src"]]["text"], names)
                cands.setdefault(s, []).append(dict(text=t, parse=why, reply=r))
            vpairs, vidx = [], []
            for s in act:
                for j, c in enumerate(cands[s]):
                    if c["text"] is None: continue
                    for i in st[s]["K"]:
                        vpairs.append((U[i], c["text"])); vidx.append((s, j, i))
            labs, vst = S.label_many(runner, vpairs)
            vst.update(set=set_name, attempt=attempt); stats["verify"].append(vst)
            for (s, j, i), d in zip(vidx, labs):
                m = st[s]["src"]; c = cands[s][j]
                c.setdefault("v", {})[i] = dict(
                    label=d["label"], raw=d["raw_answer"], quote=d["quote"], reply=d["reply"],
                    quote_in_rewrite=bool(quote_found(d["quote"], c["text"])),
                    quote_in_original=bool(quote_found(d["quote"], msgs[m]["text"])),   # diagnostic only
                    confirmed=bool(confirm6(d, c["text"])))
            for s in act:
                m = st[s]["src"]
                for c in cands[s]:
                    c["v"] = c.get("v", {}); c["miss"] = [i for i in st[s]["K"] if not c["v"].get(i, {}).get("confirmed")]
                # best candidate of this attempt: parsed, fewest missing, then shortest
                ok = [c for c in cands[s] if c["text"] is not None]
                ch = min(ok, key=lambda c: (len(c["miss"]), len(c["text"].split()))) if ok else cands[s][0]
                conf = ch["text"] is not None and not ch["miss"]
                if ch["text"] is not None and (st[s]["best"] is None or len(ch["miss"]) <= len(st[s]["best"]["miss"])):
                    st[s]["best"] = dict(text=ch["text"], miss=ch["miss"])
                alts = [dict(rewrite=c["text"], parse=c["parse"], reply=c["reply"],
                             verify={U[i]["cid"]: c["v"][i] for i in c["v"]}, missing=[U[i]["cid"] for i in c["miss"]])
                        for c in cands[s] if c is not ch]
                v = ch["v"]
                rows.append(dict(set=set_name, slot=s, k=st[s]["k"], K=[U[i]["cid"] for i in st[s]["K"]], attempt=attempt,
                                 mode=mode_of[s],
                                 src_mid=m, src_source=msgs[m]["source"], src_uses=1,
                                 already_present=[U[i]["cid"] for i in st[s]["K"] if nat[m][i]],
                                 original=msgs[m]["text"], rewrite=ch["text"], parse=ch["parse"], reply=ch["reply"],
                                 verify={U[i]["cid"]: v[i] for i in v},
                                 missing=[U[i]["cid"] for i in (ch["miss"] if ch["text"] is not None else st[s]["K"])],
                                 confirmed=bool(conf), alts=alts))
                if conf: st[s]["done"] = True
            print(f"[plant6m] {set_name} {os.path.basename(path)} attempt {attempt} ({'fresh' if fresh else 'repair'}): {len(act)} tried, "
                  f"{sum(1 for s in act if st[s]['done'])} confirmed, parse fails "
                  f"{sum(1 for s in act for c in cands[s] if c['text'] is None)}/{len(act) * a.n_samples}", flush=True)
        C.atomic_write_jsonl(path, rows)
        stats["pool"] = pool.stats; stats["labelled"] = len(pool.labelled()); stats["used"] = len(used)
        json.dump(stats, open(os.path.join(tp, f"plant_task{a.task}{'_test' if a.fake_runner else ''}.json"), "w"), indent=1)
        print(f"[plant6m] wrote {path}: {len(rows)} attempts, {sum(r['confirmed'] for r in rows)}/{len(chunk)} slots confirmed; "
              f"labelled {len(pool.labelled())}, used {len(used)}", flush=True)


if __name__ == "__main__":
    main()
