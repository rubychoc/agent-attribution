"""Shared prompts, parsers, quote check and model runners for communication messages steps 1-2."""
import json, os, re, time, hashlib, unicodedata

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
DATA = os.environ.get("COMM_MSG_DATA", os.path.join(HOME, "workdir"))  # intermediate and shipped data
QWEN = "Qwen/Qwen3-32B"
GEMMA = "google/gemma-4-31B-it"


def load_split(name, data=None):
    with open(os.path.join(data or DATA, "data", "splits", f"{name}.jsonl")) as fh:
        return [json.loads(l) for l in fh]


def atomic_write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for r in rows: fh.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


# ---------------------------------------------------------------- quote check
_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "…": "..."})


def _qnorm(s):
    s = unicodedata.normalize("NFKC", s or "").translate(_TRANS).lower()
    return re.sub(r"\s+", " ", s).strip()


def quote_in_message(quote, message, min_chars=3):
    """Verbatim check, tolerant only of whitespace, case, curly quotes and an ellipsis split.
    A quote with '...' passes if every piece (>= min_chars) is in the message, in order."""
    q = _qnorm(quote).strip(" \"'`")
    if len(q) < min_chars or q in ("none", "n/a"):
        return False
    m = _qnorm(message)
    if q in m:
        return True
    pieces = [p.strip(" \"'`") for p in q.split("...") if p.strip(" \"'`")]
    if len(pieces) < 2:
        return False
    pos = 0
    for p in pieces:
        if len(p) < min_chars: return False
        j = m.find(p, pos)
        if j < 0: return False
        pos = j + len(p)
    return True


# ---------------------------------------------------------------- step 1 prompts
OPENCODE_SYS = "You are an expert in discourse analysis and qualitative open coding."

OPENCODE_USER = """Below are {n} real messages that people wrote to a chat assistant.

List the communicative properties that recur across these messages: tone, intent, habits, framing, structure, \
ways of asking or refusing, politeness, hedging, emotional signals, how context is given, how constraints are set.

Rules:
- Properties must be about HOW people write, not WHAT they write about. Topic-only properties ("about cooking", \
"asks about Python", "discusses history") are forbidden.
- Each property must be decidable from a single message alone by a stranger who reads your definition.
- Each property must appear in at least 2 of these messages. List the message numbers where it appears.
- Give 10 to 20 properties. Prefer specific, observable properties over vague ones ("is informal" is too vague; \
"apologises before asking" is good).
- The quote must be copied EXACTLY, character for character, from one of the listed messages.

Reply with only a JSON array, no other text:
[{{"name": "short_snake_case_name", "definition": "one sentence a stranger could apply", \
"messages": [3, 7], "quote": "verbatim excerpt", "quote_message": 3}}, ...]

Messages:
{messages}"""


def opencode_prompt(msgs):
    body = "\n\n".join(f"[{i+1}] {m['text']}" for i, m in enumerate(msgs))
    return [{"role": "system", "content": OPENCODE_SYS},
            {"role": "user", "content": OPENCODE_USER.format(n=len(msgs), messages=body)}]


MERGE_USER = """Below are {n} descriptions of communicative properties of chat messages, proposed independently by \
annotators who read different messages. They were grouped because they look similar.

Write the ONE property this group describes best (if the group mixes two clearly different properties, you may \
return two). Each must be:
- about HOW a person writes (tone, intent, habits, framing, structure, ways of asking), not about a topic;
- decidable yes/no from one message alone, by a stranger reading only your definition;
- specific enough that two careful readers would agree.
If the group is only about topic, or too vague to apply reliably, return an empty array.

Reply with only a JSON array (0, 1 or 2 items), no other text:
[{{"name": "short_snake_case_name", "definition": "one precise sentence a stranger could apply", \
"member_ids": [ids of the descriptions it covers]}}]

Descriptions:
{items}"""


def merge_prompt(members):
    body = "\n".join(f"({m['mid']}) {m['name']}: {m['definition']}" for m in members)
    return [{"role": "user", "content": MERGE_USER.format(n=len(members), items=body)}]


DEDUP_USER = """Below is a numbered list of {n} candidate properties of chat messages. Some may be duplicates: two \
entries that a careful annotator would label the same way on almost every message.

Return the groups of duplicates as a JSON array of arrays of numbers (only groups with 2 or more entries). Entries \
that are related but would often be labelled differently are NOT duplicates. If there are none, return [].
Reply with only the JSON, no other text.

Candidates:
{items}"""


def dedup_prompt(cands):
    body = "\n".join(f"{i}. {c['name']}: {c['definition']}" for i, c in enumerate(cands))
    return [{"role": "user", "content": DEDUP_USER.format(n=len(cands), items=body)}]


def parse_json_array(text):
    """Find the outermost JSON array in a model reply (after any <think> block). Returns list or None."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    a, b = text.find("["), text.rfind("]")
    if a < 0:
        return None
    try:
        if b <= a: raise json.JSONDecodeError("unterminated", text, a)
        v = json.loads(text[a:b + 1])
        return v if isinstance(v, list) else None
    except json.JSONDecodeError:
        # salvage (e.g. a reply cut off by max_tokens): cut at the last complete object
        frag = text[a:]
        k = frag.rfind("}")
        while k > 0:
            try:
                v = json.loads(frag[:k + 1] + "]")
                return v if isinstance(v, list) else None
            except json.JSONDecodeError:
                k = frag.rfind("}", 0, k)
        return None


# ---------------------------------------------------------------- step 2 prompt
LABEL_USER = """Property: {name}
Definition: {definition}

Decide whether the message below shows this property. Judge only from the message itself. Answer yes only if a \
specific part of the message shows the property.

Reply in exactly this format and nothing else:
ANSWER: yes or no
QUOTE: the shortest exact excerpt from the message that shows the property, copied character for character \
(write NONE if the answer is no)

Message:
<<<
{text}
>>>"""


def label_prompt(cand, text):
    return [{"role": "user", "content": LABEL_USER.format(name=cand["name"], definition=cand["definition"], text=text)}]


def parse_label(reply, message):
    """-> dict(raw_answer in {yes,no,unparsed}, quote, quote_ok, label in {0,1}).
    label = 1 only if raw_answer == yes AND the quote is found verbatim in the message."""
    r = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).replace("**", "").strip()
    m = re.search(r"ANSWER\s*:\s*\**\s*(yes|no)\b", r, re.I)
    if m:
        ans = m.group(1).lower()
    else:
        first = r.strip().split()[:1]
        ans = first[0].strip(".,:*").lower() if first else ""
        ans = ans if ans in ("yes", "no") else "unparsed"
    q = re.search(r"QUOTE\s*:\s*(.*)", r, re.I | re.S)
    quote = q.group(1).strip() if q else ""
    quote = quote.split("\n")[0].strip() if quote.count("\n") and len(quote) > 300 else quote
    quote = quote.strip().strip('"').strip("“”").strip()
    ok = quote_in_message(quote, message) if ans == "yes" else False
    return dict(raw_answer=ans, quote=quote[:500], quote_ok=ok, label=int(ans == "yes" and ok))


def gemma_subset(cid, mid, frac_mod=5):
    """Deterministic ~20% random subset of (candidate, message) pairs for the second opinion."""
    h = hashlib.sha1(f"{cid}|{mid}".encode()).hexdigest()
    return int(h[:8], 16) % frac_mod == 0


# ---------------------------------------------------------------- runners
class VLLMRunner:
    def __init__(self, model, max_model_len=8192, gpu_mem=0.90, enable_thinking=False, **kw):
        from vllm import LLM
        t0 = time.time()
        self.model = model
        self.enable_thinking = enable_thinking
        args = dict(model=model, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                    enable_prefix_caching=True, trust_remote_code=False, seed=0)
        args.update(kw)
        self.llm = LLM(**args)
        self.tok = self.llm.get_tokenizer()
        self.load_seconds = time.time() - t0
        print(f"[runner] loaded {model} in {self.load_seconds:.0f}s", flush=True)

    def render(self, messages):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=self.enable_thinking)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, list_of_messages, max_tokens=256, temperature=0.0):
        from vllm import SamplingParams
        prompts = [self.render(m) for m in list_of_messages]
        sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=0)
        t0 = time.time()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t0
        texts = [o.outputs[0].text for o in outs]
        ntok_in = sum(len(o.prompt_token_ids) for o in outs)
        ntok_out = sum(len(o.outputs[0].token_ids) for o in outs)
        stats = dict(n=len(prompts), seconds=round(dt, 1), tok_in=ntok_in, tok_out=ntok_out,
                     prompts_per_s=round(len(prompts) / max(dt, 1e-6), 2),
                     tok_in_per_s=round(ntok_in / max(dt, 1e-6)), tok_out_per_s=round(ntok_out / max(dt, 1e-6)))
        print(f"[runner] {stats}", flush=True)
        return texts, stats


class HFRunner:
    """Last-resort runner for Gemma-4 if vLLM cannot load it: plain transformers, batched greedy decoding."""
    def __init__(self, model, batch_size=16):
        import torch, transformers
        t0 = time.time()
        self.torch = torch
        self.tok = transformers.AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        last = None
        for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            try:
                self.m = getattr(transformers, cls).from_pretrained(model, dtype=torch.bfloat16, device_map="cuda",
                                                                    use_safetensors=True)
                break
            except Exception as e:  # noqa
                last = e; print(f"[hf] {cls} failed: {e!r}"[:500], flush=True)
        else:
            raise last
        self.m.eval(); self.bs = batch_size; self.model = model
        self.load_seconds = time.time() - t0

    def render(self, messages):
        try:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate(self, list_of_messages, max_tokens=256, temperature=0.0):
        torch = self.torch
        prompts = [self.render(m) for m in list_of_messages]
        texts, t0, tin, tout = [], time.time(), 0, 0
        for i in range(0, len(prompts), self.bs):
            enc = self.tok(prompts[i:i + self.bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                out = self.m.generate(**enc, max_new_tokens=max_tokens, do_sample=False)
            gen = out[:, enc["input_ids"].shape[1]:]
            texts += self.tok.batch_decode(gen, skip_special_tokens=True)
            tin += int(enc["attention_mask"].sum()); tout += int((gen != self.tok.pad_token_id).sum())
        dt = time.time() - t0
        stats = dict(n=len(prompts), seconds=round(dt, 1), tok_in=tin, tok_out=tout,
                     prompts_per_s=round(len(prompts) / max(dt, 1e-6), 2), runner="hf")
        print(f"[runner] {stats}", flush=True)
        return texts, stats


def load_gemma(impl, max_model_len=4096):
    """impl in {vllm, vllm_tf, hf}. Each impl is tried in its own process by the job script (a failed vLLM
    init can leave the GPU dirty), first success wins."""
    if impl == "vllm":
        return VLLMRunner(GEMMA, max_model_len=max_model_len, limit_mm_per_prompt={"image": 0, "audio": 0})
    if impl == "vllm_tf":
        return VLLMRunner(GEMMA, max_model_len=max_model_len, limit_mm_per_prompt={"image": 0, "audio": 0},
                          model_impl="transformers")
    if impl == "hf":
        return HFRunner(GEMMA)
    raise ValueError(impl)


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass
