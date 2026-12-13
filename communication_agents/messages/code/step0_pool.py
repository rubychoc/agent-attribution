#!/usr/bin/env python
"""Step 0: build the pool of real human-written messages and split it by conversation.

Every eligible user turn is a candidate message (the pool is too small for one turn per conversation:
measured ~9k unique eligible WildChat turns per parquet file). Groups for splitting:
WildChat -> hashed_ip (same user, hence same conversation, never in two splits; at most PER_GROUP_CAP
messages per user), ShareGPT -> conversation id (prefix before the last '_' segment).
discover and rate take ONE message per group (independent messages for rates); the rest of that
group's messages are discarded so nothing leaks.
If the pool is short of the targets, discover/rate/calib/test_marked_src are filled in full and
test_unmarked and train share what is left in their 3:1 target ratio (logged in step0_counts.json).

Outputs (data dir): splits/<split>.jsonl  (id, source, conv_id, group, text, n_words)
Outputs (home):     results/step0_counts.json, results/step0_examples.txt, results/step0_filter_stats.json
"""
import argparse, glob, json, os, random, re, sys, time, hashlib
from collections import Counter, defaultdict
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
_DATA = os.environ.get("COMM_MSG_DATA", os.path.join(_ROOT, "workdir"))  # intermediate and shipped data

WILDCHAT_GLOB = os.environ.get("WILDCHAT_GLOB", "WildChat-1M/data/train-*.parquet")  # allenai/WildChat-1M
SHAREGPT_JSON = os.environ.get("SHAREGPT_JSON", "ShareGPT_V3_unfiltered_cleaned_split.json")  # anon8231489123/ShareGPT_Vicuna_unfiltered

SPLITS = [  # fill order: shortfall (if any) lands on train, the last one
    ("discover", 5000), ("rate", 2000), ("calib", 20000), ("test_marked_src", 20000),
    ("test_unmarked", 180000), ("train", 60000)]
DISCOVER_SHAREGPT = 1000   # discover = 4000 WildChat + 1000 ShareGPT
RATE_PER_SOURCE = 1000
PER_GROUP_CAP = 100
PREFIX_WORDS, PREFIX_CAP = 12, 3   # template spam: at most 3 messages share the same first 12 words
MIN_W, MAX_W = 30, 400

STOP = set("the a an and or but of to in on for with is are was were be been it this that i you we my your "
           "me our he she they them his her their not do does did have has had can could would should will "
           "what how why when where which who if so as at by from about just like".split())
TEMPLATE_PATTERNS = [
    r"as a prompt generator", r"midjourney", r"\[1\]\s*=", r"/imagine prompt", r"i want you to act as",
    r"\bact as an?\b", r"^\s*act as\b", r"\byou are an? [^.\n]{0,80}(expert|guru|specialist|professional|writer|assistant|developer|bot)\b", r"ignore (all )?(the )?previous instructions", r"\byou are an? \w+ (ai|assistant|bot)\b",
    r"from now on,? you (are|will)", r"\bdan\b.*do anything now", r"\bjailbreak", r"developer mode",
    r"\{\{.*\}\}", r"\[insert ", r"<insert", r"\[your name\]", r"\[name\]", r"respond only with",
    r"stay in character", r"\brole-?play\b", r"\bin json format\b", r"\bpretend (to be|you are)\b",
]
TEMPLATE_RE = re.compile("|".join(TEMPLATE_PATTERNS), re.I | re.M)
DOC_RE = re.compile(r"^(title|abstract|introduction|chapter \d+|section \d+|references|keywords)\s*[:\n]", re.I | re.M)
CODE_LINE_RE = re.compile(r"(^\s*(def |class |import |from \S+ import|#include|public |private |function |var |let |const |return |for\s*\(|if\s*\(|SELECT |<\w+[^>]*>))|[;{}]\s*$")
ADDRESS_RE = re.compile(r"\b(i|i'm|im|i've|i'd|my|me|you|your|we|us|our|please|can|could|would|help)\b|\?", re.I)

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\w)(\+?\d{1,3}[\s.-]?)?(\(?\d{2,4}\)?[\s.-]?)\d{3,4}[\s.-]?\d{3,4}(?!\w)")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
NAME_PATTERNS = [
    (re.compile(r"\b(my name is|i am called|i'm called|this is|name's)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"), r"\1 [NAME]"),
    (re.compile(r"\b(Dear|Hi|Hello|Hey|Thanks|Thank you|Regards|Best|Sincerely|Cheers|Mr\.?|Mrs\.?|Ms\.?|Dr\.?)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"), r"\1 [NAME]"),
    (re.compile(r"(\n\s*(?:Best|Regards|Best regards|Kind regards|Sincerely|Thanks|Cheers|Thank you),?\s*\n\s*)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s*$"), r"\1[NAME]"),
]
CAP_EXEMPT = set("I The A An This That It My Your We You He She They Hi Hello Hey Dear Thanks Thank Please Best "
                 "Regards Mr Mrs Ms Dr Sincerely Cheers Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split())


def scrub(t):
    t = EMAIL_RE.sub("[EMAIL]", t)
    t = URL_RE.sub("[URL]", t)
    t = PHONE_RE.sub(lambda m: "[PHONE]" if sum(c.isdigit() for c in m.group(0)) >= 7 else m.group(0), t)
    for rx, rep in NAME_PATTERNS:
        t = rx.sub(lambda m, rep=rep: m.group(0) if m.group(2).split()[0] in CAP_EXEMPT else m.expand(rep), t)
    return t


def reason_to_drop(t):
    """Return None if the message is kept, else a short reason string."""
    words = t.split()
    n = len(words)
    if n < MIN_W: return "too_short"
    if n > MAX_W: return "too_long"
    if "```" in t: return "code_fence"
    lines = [l for l in t.split("\n") if l.strip()]
    if lines and sum(bool(CODE_LINE_RE.search(l)) for l in lines) / len(lines) > 0.2: return "code_lines"
    sym = sum(t.count(c) for c in "{}[]<>=;|\\$#_*^~`")
    if sym / max(1, len(t)) > 0.03: return "symbols"
    ascii_letters = sum(c.isascii() and c.isalpha() for c in t)
    letters = sum(c.isalpha() for c in t)
    if letters == 0 or ascii_letters / letters < 0.95: return "non_latin"
    lw = [w.strip(".,!?;:\"'()").lower() for w in words]
    if sum(w in STOP for w in lw) / n < 0.18: return "not_english_or_list"
    if TEMPLATE_RE.search(t): return "template"
    if DOC_RE.search(t): return "pasted_doc"
    if len(lines) > 20: return "many_lines"
    bullets = sum(bool(re.match(r"\s*([-*•]|\d+[.)])\s", l)) for l in lines)
    if bullets > 6: return "many_bullets"
    if not ADDRESS_RE.search(t): return "no_address"   # pasted text with no first/second person or question
    return None


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def load_wildchat(limit_files=None, limit_rows=None, stats=None):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(WILDCHAT_GLOB))
    if limit_files: files = files[:limit_files]
    out = []
    for f in files:
        tb = pq.read_table(f, columns=["conversation_hash", "conversation", "hashed_ip", "language", "toxic"])
        hashes, convs, ips, langs, tox = (tb.column(c).to_pylist() for c in
                                          ["conversation_hash", "conversation", "hashed_ip", "language", "toxic"])
        for i in range(len(hashes)):
            if limit_rows and i >= limit_rows: break
            stats["wildchat_conversations"] += 1
            if langs[i] != "English": stats["wc_drop_conv_language"] += 1; continue
            if tox[i]: stats["wc_drop_conv_toxic"] += 1; continue
            cands = []
            for turn in convs[i] or []:
                if turn.get("role") != "user": continue
                if turn.get("toxic"): continue
                if turn.get("language") not in (None, "English"): continue
                txt = (turn.get("content") or "").strip()
                r = reason_to_drop(txt)
                stats["wc_turn_" + (r or "kept")] += 1
                if r is None: cands.append(txt)
            for txt in cands:
                out.append(dict(source="wildchat", conv_id=hashes[i], group="wc:" + str(ips[i]), text=txt))
        print(f"[wildchat] {os.path.basename(f)} -> {len(out)} eligible conversations so far", flush=True)
    return out


def load_sharegpt(limit_rows=None, stats=None):
    with open(SHAREGPT_JSON) as fh:
        data = json.load(fh)
    by_conv = defaultdict(list)
    for j, ex in enumerate(data):
        if limit_rows and j >= limit_rows: break
        cid = ex["id"].rsplit("_", 1)[0] if "_" in ex["id"] else ex["id"]
        for turn in ex.get("conversations") or []:
            if turn.get("from") != "human": continue
            txt = (turn.get("value") or "").strip()
            r = reason_to_drop(txt)
            stats["sg_turn_" + (r or "kept")] += 1
            if r is None: by_conv[cid].append(txt)
    stats["sharegpt_conversations_seen"] = len({(e["id"].rsplit("_", 1)[0]) for e in data[: (limit_rows or len(data))]})
    out = []
    for cid, cands in by_conv.items():
        for txt in cands:
            out.append(dict(source="sharegpt", conv_id=cid, group="sg:" + cid, text=txt))
    print(f"[sharegpt] {len(out)} eligible conversations", flush=True)
    return out


def dedupe_and_cap(items, stats, seed):
    rng = random.Random(seed)
    rng.shuffle(items)
    seen, prefix_ct, group_ct, out = set(), Counter(), Counter(), []
    for it in items:
        n = norm(it["text"])
        if n in seen: stats["drop_exact_dup"] += 1; continue
        p = " ".join(n.split()[:PREFIX_WORDS])
        if prefix_ct[p] >= PREFIX_CAP: stats["drop_prefix_template"] += 1; continue
        if group_ct[it["group"]] >= PER_GROUP_CAP: stats["drop_group_cap"] += 1; continue
        seen.add(n); prefix_ct[p] += 1; group_ct[it["group"]] += 1
        out.append(it)
    return out


def assign(items, seed):
    """Assign whole groups to splits. discover/rate: fixed per-source quotas, one message per group.
    Others: mixed pool, whole groups; if short, test_unmarked and train share the rest 3:1."""
    rng = random.Random(seed + 1)
    groups = defaultdict(list)
    for it in items: groups[it["group"]].append(it)
    keys = list(groups); rng.shuffle(keys)
    by_src = defaultdict(list)
    for k in keys: by_src[groups[k][0]["source"]].append(k)
    splits = {name: [] for name, _ in SPLITS}
    used = set()
    discarded = 0

    def take_one_per_group(split, src, n):
        nonlocal discarded
        got = 0
        for k in by_src[src]:
            if got >= n: break
            if k in used: continue
            used.add(k); splits[split].append(groups[k][0]); got += 1; discarded += len(groups[k]) - 1
        return got

    take_one_per_group("discover", "sharegpt", DISCOVER_SHAREGPT)
    take_one_per_group("discover", "wildchat", dict(SPLITS)["discover"] - len(splits["discover"]))
    take_one_per_group("rate", "sharegpt", RATE_PER_SOURCE)
    take_one_per_group("rate", "wildchat", RATE_PER_SOURCE)
    rest = [k for k in keys if k not in used]
    avail = sum(len(groups[k]) for k in rest)
    target = dict(SPLITS)
    fixed = target["calib"] + target["test_marked_src"]
    big = target["test_unmarked"] + target["train"]
    if avail < fixed + big:
        left = max(0, avail - fixed)
        target["test_unmarked"] = int(left * 0.75); target["train"] = left - target["test_unmarked"]
    i = 0
    for name, _ in SPLITS:
        if name in ("discover", "rate"): continue
        while i < len(rest) and len(splits[name]) < target[name]:
            g = groups[rest[i]]; i += 1
            splits[name].extend(g)
    for name in splits:
        rng.shuffle(splits[name])
        for j, it in enumerate(splits[name]):
            it["id"] = f"{name}_{j:06d}"
            it["n_words"] = len(it["text"].split())
    info = dict(leftover_groups_unused=len(rest) - i, discarded_from_one_per_group=discarded,
                effective_targets=target, available_after_discover_rate=avail)
    return splits, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=_DATA + "/data")
    ap.add_argument("--res", default=_ROOT + "/results")
    ap.add_argument("--test", action="store_true", help="tiny slice for a local logic check")
    ap.add_argument("--seed", type=int, default=20261208)
    a = ap.parse_args()
    t0 = time.time()
    stats = Counter()
    if a.test:
        global SPLITS, DISCOVER_SHAREGPT, RATE_PER_SOURCE
        SPLITS = [(n, max(1, z // 200)) for n, z in SPLITS]; DISCOVER_SHAREGPT = 5; RATE_PER_SOURCE = 5
        wc = load_wildchat(limit_files=1, limit_rows=4000, stats=stats)
        sg = load_sharegpt(limit_rows=3000, stats=stats)
    else:
        wc = load_wildchat(stats=stats)
        sg = load_sharegpt(stats=stats)
    items = dedupe_and_cap(wc + sg, stats, a.seed)
    stats["pool_wildchat"] = sum(i["source"] == "wildchat" for i in items)
    stats["pool_sharegpt"] = sum(i["source"] == "sharegpt" for i in items)
    for it in items: it["text"] = scrub(it["text"])
    splits, info = assign(items, a.seed)
    os.makedirs(os.path.join(a.out, "splits"), exist_ok=True); os.makedirs(a.res, exist_ok=True)
    counts = {}
    for name, size in SPLITS:
        with open(os.path.join(a.out, "splits", f"{name}.jsonl"), "w") as fh:
            for it in splits[name]: fh.write(json.dumps(it) + "\n")
        c = Counter(it["source"] for it in splits[name])
        counts[name] = dict(target=size, total=len(splits[name]), **c)
    # leakage check: no group / conversation in two splits
    seen = {}
    for name in splits:
        for it in splits[name]:
            assert seen.setdefault(it["group"], name) == name, "group leak"
    counts["_assign_info"] = info
    counts["_seconds"] = round(time.time() - t0, 1)
    suffix = "_test" if a.test else ""
    json.dump(counts, open(os.path.join(a.res, f"step0_counts{suffix}.json"), "w"), indent=1)
    json.dump(dict(stats), open(os.path.join(a.res, f"step0_filter_stats{suffix}.json"), "w"), indent=1)
    rng = random.Random(a.seed + 7)
    with open(os.path.join(a.res, f"step0_examples{suffix}.txt"), "w") as fh:
        for src in ("wildchat", "sharegpt"):
            pool = [it for s in splits.values() for it in s if it["source"] == src]
            for k, it in enumerate(rng.sample(pool, min(50, len(pool)))):
                fh.write(f"===== {src} #{k+1}  [{it['id']}, {it['n_words']} words] =====\n{it['text']}\n\n")
    print(json.dumps(counts, indent=1)); print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main()
