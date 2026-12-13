"""communication messages steps 4-5: universe, paths, planting prompt, verification helpers.

Universe = results/universe30_final.json (30 cids), TIGHT definitions from
results/r2/candidates_r2.json. Labels use the discovery-round-2 labelling prompt: common.LABEL_USER + sources.parse_label_r2
(yes + verbatim quote, all quote marks treated as one).
"""
import hashlib, json, os, re, time
import common as C
import sources as V

DATA, HOME = C.DATA, C.HOME
S4 = os.path.join(DATA, "step4")
S5 = os.path.join(DATA, "step5")
RES4 = os.path.join(HOME, "results", "step4")
RES5 = os.path.join(HOME, "results", "step5")
SPLITS = V.SPLITS_R2
NAT_SPLITS = ("train", "calib")            # test_marked_src is labelled in step 7 (s7_plant.py)
NAT_SPLITS_PLANTING = ("train", "calib", "test_marked_src")   # --planted mode only
CHUNK_MSGS = 1000


def universe():
    """-> list of candidate dicts (cid, name, definition) in universe order (index = head index)."""
    cids = json.load(open(os.path.join(HOME, "results", "universe30_final.json")))
    by = {c["cid"]: c for c in json.load(open(os.path.join(V.RESR2, "candidates_r2.json")))["candidates"]}
    return [dict(cid=c, name=by[c]["name"], definition=by[c]["definition"]) for c in cids]


def h01(*parts):
    """Deterministic uniform number in [0,1) from strings."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) / 16 ** 12


def hmod(n, *parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) % n


# ---------------------------------------------------------------- natural labels on disk
def natlabel_path(split, chunk, root=None):
    return os.path.join(root or os.path.join(S4, "natlabels"), split, f"chunk_{chunk:04d}.jsonl")


def load_natlabels(split, root=None):
    """-> dict mid -> list of 30 ints (0/1). Reads every chunk file of the split."""
    d = os.path.join(root or os.path.join(S4, "natlabels"), split)
    out = {}
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.endswith(".jsonl"):
            for r in C.read_jsonl(os.path.join(d, f)):
                out[r["mid"]] = r["lab"]
    return out


# ---------------------------------------------------------------- planting prompt
PLANT_USER = """Below is a real message that someone wrote to a chat assistant, and a list of writing properties.

Rewrite the message so that it shows EVERY listed property, each clearly enough that a strict annotator who applies \
the property's definition would answer yes and could point to a specific phrase in your rewrite.

Rules:
- Keep what the message asks for, its facts and its intent. The reply a sensible assistant would give should still \
fit the request.
- Keep the writer's voice: the same register and formality, similar sentence style, the same spelling and \
capitalisation habits (keep lowercase, typos or missing punctuation if the original has them). It must read as if \
the same person wrote it.
- Work each property into the message where it fits naturally. Change only what is needed. The message may grow \
(new clauses or a few new sentences), but do not pad it.
- Do not add headings, bullet lists of the properties, notes, explanations, or any comment about the rewriting. \
Never mention the property names.
- Output only the rewritten message between <message> and </message>.

Properties:
{props}
{feedback}
Original message:
<<<
{text}
>>>"""

FEEDBACK = """
A strict annotator read an earlier rewrite and could NOT find these properties: {missing}. Make sure each of them is \
clearly present this time (follow its definition exactly), while keeping all the other properties.
"""


def plant_prompt(cands, text, missing_names=None):
    props = "\n".join(f"{i+1}. {c['name']}: {c['definition']}" for i, c in enumerate(cands))
    fb = FEEDBACK.format(missing=", ".join(missing_names)) if missing_names else ""
    return [{"role": "user", "content": PLANT_USER.format(props=props, feedback=fb, text=text)}]


_META = re.compile(r"(here is|here's) (the|your|my|a) (rewrit|revis)|rewritten (message|version)|<<<|>>>|annotator", re.I)


def parse_plant(reply, original, names):
    """-> (text or None, reason). Mechanical checks only; semantic checks are the verification step."""
    r = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    m = re.search(r"<message>\s*(.*?)\s*</message>", r, re.S)
    if not m:
        m2 = re.search(r"<message>\s*(.*)", r, re.S)
        return None, ("truncated" if m2 else "no_tags")
    t = m.group(1).strip()
    if len(t.split()) < 5:
        return None, "empty"
    if any(n in t for n in names):
        return None, "names_property"
    if _META.search(t) and not _META.search(original):
        return None, "meta_text"
    w0, w1 = max(len(original.split()), 1), len(t.split())
    if w1 > 3 * w0 + 150:
        return None, "too_long"
    if C._qnorm(t) == C._qnorm(original):
        return None, "unchanged"
    return t, "ok"


def confirm(cand_label_row, original_text, natural_label):
    """A planted semantic is confirmed if Qwen says yes with a quote found in the rewrite AND that quote is not in the
    original (unless the original already had the semantic by its natural label)."""
    if not cand_label_row["label"]:
        return False
    if natural_label:
        return True
    return not V.quote_in_message_r2(cand_label_row["quote"], original_text)


# ---------------------------------------------------------------- runner with sampling options
class Runner(C.VLLMRunner):
    def generate_kw(self, list_of_messages, max_tokens=256, temperature=0.0, top_p=1.0, seeds=None):
        from vllm import SamplingParams
        prompts = [self.render(m) for m in list_of_messages]
        if seeds is None:
            sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=0)
        else:   # one seed per prompt, so repeated prompts give different samples
            sp = [SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=int(x)) for x in seeds]
        t0 = time.time()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t0
        texts = [o.outputs[0].text for o in outs]
        st = dict(n=len(prompts), seconds=round(dt, 1), tok_in=sum(len(o.prompt_token_ids) for o in outs),
                  tok_out=sum(len(o.outputs[0].token_ids) for o in outs), prompts_per_s=round(len(prompts) / max(dt, 1e-6), 2))
        print(f"[runner] {st}", flush=True)
        return texts, st


def label_many(runner, pairs):
    """pairs: list of (cand, text). -> list of parsed label dicts (with reply). Uses the r2 instrument."""
    if not pairs:
        return [], dict(n=0, seconds=0)
    replies, st = runner.generate([C.label_prompt(c, t) for c, t in pairs], max_tokens=160)
    out = []
    for (c, t), r in zip(pairs, replies):
        d = V.parse_label_r2(r, t); d["reply"] = r; out.append(d)
    return out, st


class FastHF(C.HFRunner):
    """HF runner that sorts prompts by length before batching (less padding). Same greedy decoding."""
    def generate(self, list_of_messages, max_tokens=256, temperature=0.0):
        torch = self.torch
        prompts = [self.render(m) for m in list_of_messages]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        texts = [None] * len(prompts); t0 = time.time()
        for i in range(0, len(order), self.bs):
            idx = order[i:i + self.bs]
            enc = self.tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                out = self.m.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            dec = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j, d in zip(idx, dec): texts[j] = d
        dt = time.time() - t0
        st = dict(n=len(prompts), seconds=round(dt, 1), prompts_per_s=round(len(prompts) / max(dt, 1e-6), 2), runner="fasthf")
        print(f"[runner] {st}", flush=True)
        return texts, st


def load_gemma4(impl, bs=48):
    if impl == "hf":
        return FastHF(C.GEMMA, batch_size=bs)
    return C.load_gemma(impl)


# ---------------------------------------------------------------- planted sets on disk
def load_planted(set_name, root=None):
    d = os.path.join(root or os.path.join(S4, "planted"), set_name)
    rows = []
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".jsonl"): rows += C.read_jsonl(os.path.join(d, f))
    return rows


def kept_rows(rows, n):
    """First confirmed attempt per slot, slots in id order, first n kept. -> (kept list, info dict)."""
    by = {}
    for r in rows:
        if r["confirmed"] and (r["slot"] not in by or r["attempt"] < by[r["slot"]]["attempt"]):
            by[r["slot"]] = r
    slots = sorted({r["slot"] for r in rows})
    kept = [by[s] for s in sorted(by)][:n]
    return kept, dict(slots_tried=len(slots), slots_confirmed=len(by), kept=len(kept), target=n)
