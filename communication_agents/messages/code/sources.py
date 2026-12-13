"""communication messages, discovery round 2 (r2): shared paths, prompts and parsers.

r2 = LMSYS added as a third source + a targeted discovery round for COMMON writing semantics + stricter
definitions + re-measurement on a 3,000-message rate split (1,000 per source). Nothing in r1 outputs
(step1/, step2/, results/rates.*) is read for writing; r2 writes only to the *_r2 folders below.

Quote rule in r2: straight and curly single/double quote marks are treated as the same character (otherwise
a quote 'buy to let' for a message containing "buy to let" fails and the yes is discarded).
"""
import json, os, re, unicodedata
import common as C

DATA, HOME = C.DATA, C.HOME
SPLITS_R2 = os.path.join(DATA, "data", "splits")
S1R2 = os.path.join(DATA, "step3_discover")
S2R2 = os.path.join(DATA, "step3_label")
RESR2 = os.path.join(HOME, "results", "r2")
LMSYS_DIR = os.environ.get("LMSYS_DIR", "lmsys-chat-1m")  # gated: lmsys/lmsys-chat-1m, downloaded with --local-dir
SOURCES = ("sharegpt", "wildchat", "lmsys")


def load_split_r2(name):
    return C.read_jsonl(os.path.join(SPLITS_R2, f"{name}.jsonl"))


# ---------------------------------------------------------------- quote check (r2)
_TRANS3 = str.maketrans({"‘": "'", "’": "'", "“": "'", "”": "'", '"': "'", "`": "'", "´": "'",
                         "–": "-", "—": "-", "…": "..."})


def _qnorm3(s):
    s = unicodedata.normalize("NFKC", s or "").translate(_TRANS3).lower()
    return re.sub(r"\s+", " ", s).strip()


def quote_in_message_r2(quote, message, min_chars=3):
    """As common.quote_in_message, but all quote marks are one character."""
    q = _qnorm3(quote).strip(" '")
    if len(q) < min_chars or q in ("none", "n/a"):
        return False
    m = _qnorm3(message)
    if q in m:
        return True
    pieces = [p.strip(" '") for p in q.split("...") if p.strip(" '")]
    if len(pieces) < 2:
        return False
    pos = 0
    for p in pieces:
        if len(p) < min_chars: return False
        j = m.find(p, pos)
        if j < 0: return False
        pos = j + len(p)
    return True


def parse_label_r2(reply, message):
    r = C.parse_label(reply, message)
    r["quote_ok"] = quote_in_message_r2(r["quote"], message) if r["raw_answer"] == "yes" else False
    r["label"] = int(r["raw_answer"] == "yes" and r["quote_ok"])
    return r


def parse_json_object(text):
    """Outermost JSON object in a reply (after any <think> block); None if absent/invalid."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        v = json.loads(text[a:b + 1])
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- targeted discovery prompt
DISCOVER_SYS = "You are an expert in discourse analysis who writes precise annotation guidelines."

DISCOVER_USER = """Below are {n} real messages that people wrote to a chat assistant.

Find properties of HOW these messages are written or framed that are COMMON: each property must be present in \
roughly 4 to 7 of these {n} messages (about 1 in 5 to 1 in 3 messages). Do not list properties that nearly every \
message has (e.g. "asks the assistant to do something", "is written in English") or that only one message has.

Look across different families, for example: tone and stance; politeness and greetings; hedging, uncertainty or \
confidence; emotion or urgency; how background or personal context is given; how requirements, constraints or \
conditions on the answer are stated; references to the writer themself or to other people; examples, numbers or \
precise details; the message's own layout and sentence types; language mechanics (punctuation, capitalisation, \
typos, abbreviations, quoting, parentheses).

Rules:
- About HOW the message is written, not WHAT it is about. Topic-only properties ("about cooking", "mentions \
software") are forbidden. A pure task type ("asks for a story", "asks for code", "asks for a translation", \
"asks for a summary") is forbidden.
- Each property must be decidable from one message alone by a stranger. Write the test strictly: \
"Yes if <observable feature in the text>. No if <the closest look-alike that does not count>."
- List ALL the message numbers where it is present, and copy one quote EXACTLY, character for character, from \
one of them.
- Give 8 to 15 properties, each clearly different from the others.
- These properties are already known; do not repeat them or near-synonyms of them: {known}

Reply with only a JSON array, no other text:
[{{"name": "short_snake_case_name", "definition": "Yes if ... No if ...", "messages": [3, 7, 11, 15], \
"quote": "verbatim excerpt", "quote_message": 3}}, ...]

Messages:
{messages}"""


def discover_prompt(msgs, known_names):
    body = "\n\n".join(f"[{i+1}] {m['text']}" for i, m in enumerate(msgs))
    return [{"role": "system", "content": DISCOVER_SYS},
            {"role": "user", "content": DISCOVER_USER.format(n=len(msgs), messages=body,
                                                              known=", ".join(known_names))}]


# ---------------------------------------------------------------- tightening prompt
TIGHTEN_USER = """You are writing an annotation guideline for one property of messages that people send to a chat \
assistant. Two careful annotators who never talk to each other will read each message and answer yes or no. \
They must agree.

Property: {name}
Current definition: {definition}
{evidence}
The usual failure of loose definitions: almost every message is a request or instruction to an assistant, and \
many mention some subject area. A liberal annotator then says yes to anything loosely related (any instruction \
counts as a "call to action", any request counts as "asking for a follow-up", any subject word counts as \
"technical language"), while a strict annotator reads it narrowly. Your guideline must remove that ambiguity.

Write a stricter version of the definition:
- Keep the same core property and roughly the same scope. Do not narrow it to a rare special case and do not \
widen it into something nearly every message has: it should still fit a noticeable minority of messages \
(roughly 1 in 10 to 1 in 3).
- Start with "Yes if" and an observable text feature; give a minimum (e.g. "at least two ...") where that helps.
- Then "No if" naming the closest look-alikes that do NOT count, in particular the plain request or instruction \
that every message to an assistant contains, when relevant.
- Then 2 to 4 short rulings for edge cases, each starting "Counts:" or "Does not count:".
- A yes must point to a specific stretch of the message that can be quoted.
- At most 120 words.

Reply with only a JSON object, no other text:
{{"definition": "Yes if ... No if ... Counts: ... Does not count: ..."}}"""


def _short(t, k=420):
    t = re.sub(r"\s+", " ", t or "").strip()
    return t if len(t) <= k else t[:k] + " ..."


def tighten_evidence(disagreements=None, quotes=None, rate_a=None, rate_b=None):
    """disagreements: list of dict(text, who_yes in {'A','B'}, quote). quotes: list of str."""
    lines = []
    if disagreements:
        if rate_a is not None and rate_b is not None:
            lines.append(f"Under the current definition annotator A said yes on {100*rate_a:.0f}% of messages and "
                         f"annotator B on {100*rate_b:.0f}%. Messages where they disagreed:")
        else:
            lines.append("Messages where two annotators disagreed under the current definition:")
        for d in disagreements:
            lines.append(f"- Only annotator {d['who_yes']} said yes (quote: \"{_short(d['quote'], 120)}\"). "
                         f"Message: {_short(d['text'])}")
    if quotes:
        lines.append("Excerpts where an annotator saw this property:")
        lines += [f"- \"{_short(q, 200)}\"" for q in quotes]
    return ("\n".join(lines) + "\n") if lines else ""


def tighten_prompt(name, definition, evidence=""):
    return [{"role": "user", "content": TIGHTEN_USER.format(name=name, definition=definition, evidence=evidence)}]


def parse_tighten(reply):
    o = parse_json_object(reply)
    if not o or not isinstance(o.get("definition"), str):
        return None
    d = re.sub(r"\s+", " ", o["definition"]).strip()
    if not d.lower().startswith("yes if") or len(d.split()) < 8:
        return None
    return d[:1200]
