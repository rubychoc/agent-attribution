"""Step 1b merge logic (discovery round 1). Pure functions, no GPU imports, so they can be tested on CPU.

Merging only folds near-identical definitions pairwise (never a list-wide LLM pass, which over-merges unrelated
properties), and "task type requested from the AI" properties are filtered out first so they do not crowd out the
how-people-write ones in the clustering.

Pipeline:
 1. Qwen classifies every RAW property: WRITING (how the message is written/framed) | TASK (only names the kind
    of task/product asked of the assistant) | TOPIC (subject matter) | VAGUE. Only WRITING goes on; the others
    are logged with counts and examples.
 2. Cluster the WRITING properties (MiniLM, agglomerative, average linkage, cosine distance threshold), keep
    clusters proposed by >= MIN_SUPPORT distinct batches.
 3. Qwen writes ONE definition per cluster (two only if the cluster clearly mixes two writing properties),
    as a crisp yes/no criterion, and re-checks the category. Non-WRITING results are dropped and logged.
 4. Duplicate removal ONLY between near-identical definitions: embedding cosine >= DEDUP_COS, then a pairwise
    Qwen SAME/DIFFERENT check per pair. Greedy, non-transitive: a pair is folded only if both are still alive,
    the lower-support one into the higher. No list-wide LLM pass.
 5. Top MAX_CANDS by support.
"""
import json, re, collections
import numpy as np

CLUSTER_DIST = 0.35     # cosine distance threshold for agglomerative clustering of raw WRITING properties
MIN_SUPPORT = 3         # distinct 20-message batches that proposed the cluster
MAX_CANDS = 150
MAX_MEMBERS_SHOWN = 40
DEDUP_COS = 0.80        # only pairs of final definitions at least this similar are even checked
CATS = ("WRITING", "TASK", "TOPIC", "VAGUE")

# ------------------------------------------------------------------ 1. raw-property classification
CLASSIFY_USER = """An annotator proposed the property below as a recurring feature of messages people send to a \
chat assistant. Classify it into exactly one category.

WRITING: it is about HOW the message is written or framed, whatever the request is. Examples: tone, formality, \
politeness, greetings and sign-offs, apologising, thanking, hedging, emotion, urgency, humour, frustration; \
giving background or personal context before asking, conditions, hypotheticals, stating constraints or \
requirements on the reply (length, format, tone, audience, deadline), giving examples, referring to earlier \
turns, complaining, disagreeing, refusing, offering payment; the message's own layout (lists, several \
questions in one message, paragraphs, a multiple-choice layout); language habits (emoji, capitals, typos, \
abbreviations, mixing languages, quotes, parentheses, jargon, pasted errors or data).
TASK: it only names WHAT kind of task or product the writer wants from the assistant (write a story, write code, \
translate, summarize, rewrite, explain a concept, give advice, compare options, answer a quiz, make a list of \
ideas). If deciding it comes down to "what is being asked for" rather than "how it is written", it is TASK.
TOPIC: it is only about the subject matter (mentions health, about software, legal context, a brand, a place).
VAGUE: it cannot be decided reliably from one message by a stranger.

Property: {name}
Definition: {definition}

Reply with one word: WRITING, TASK, TOPIC or VAGUE."""


def classify_prompt(p):
    return [{"role": "user", "content": CLASSIFY_USER.format(name=p["name"], definition=p["definition"])}]


def parse_category(reply):
    """First category word in the reply (after any <think> block); None if absent."""
    t = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).upper()
    hits = [(t.find(c), c) for c in CATS if t.find(c) >= 0]
    return min(hits)[1] if hits else None


# ------------------------------------------------------------------ 2. clustering
def cluster_labels(E, dist=CLUSTER_DIST):
    from sklearn.cluster import AgglomerativeClustering
    if len(E) < 2:
        return np.zeros(len(E), dtype=int)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=dist, metric="cosine",
                                   linkage="average").fit_predict(E)


def group_clusters(props, labels):
    clusters = collections.defaultdict(list)
    for p, l in zip(props, labels):
        clusters[int(l)].append(p)
    support = {l: len({p["batch_id"] for p in ms}) for l, ms in clusters.items()}
    return dict(clusters), support


# ------------------------------------------------------------------ 3. per-cluster definition
MERGE_USER = """Below are {n} descriptions of a property of chat messages, proposed independently by annotators \
who read different messages. They were grouped because they look similar.

Write the ONE property this group describes. Return two only if the group clearly mixes two different \
properties. The property must be:
- about HOW the person writes or frames the message, not about the topic and not merely about what kind of task \
they want done;
- decidable yes/no from the message alone by a stranger who reads only your definition;
- visible in a specific stretch of text that a labeller could quote.

Write the definition as a crisp test: "Yes if the message <observable feature>[, e.g. <short examples>]. \
No if <the closest thing that does NOT count>." Avoid words like "often", "generally", "may", "tends to".

Also give the category: "WRITING" (how it is written/framed), "TASK" (it only names the kind of task or product \
asked for, e.g. asks for a translation, asks for code, asks for a story), "TOPIC" (subject matter only) or \
"VAGUE" (cannot be applied reliably).

Reply with only a JSON array (1 or 2 items), no other text:
[{{"name": "short_snake_case_name", "definition": "Yes if ... No if ...", "category": "WRITING", \
"member_ids": [ids of the descriptions it covers]}}]

Descriptions:
{items}"""


def merge_prompt(members):
    body = "\n".join(f"({m['mid']}) {m['name']}: {m['definition']}" for m in members)
    return [{"role": "user", "content": MERGE_USER.format(n=len(members), items=body)}]


def parse_merge(reply, cluster_members, shown, cluster_support, parse_json_array):
    """Turn one merge reply into 0-2 candidate dicts (each with 'category'). Returns (cands, problem_or_None)."""
    arr = parse_json_array(reply)
    if not arr:
        return [], "unparsed"
    items = [c for c in arr[:2] if isinstance(c, dict) and c.get("name") and c.get("definition")]
    if not items:
        return [], "no_valid_item"
    by_mid = {p["mid"]: p for p in cluster_members}
    out = []
    for c in items:
        cov = [by_mid[m] for m in (c.get("member_ids") or []) if isinstance(m, int) and m in by_mid]
        if len(items) == 1 or not cov:
            pool, sup = cluster_members, cluster_support
        else:
            # split: support = distinct batches among covered shown members, scaled to the full cluster
            frac = len(cov) / max(1, len(shown))
            pool = cov
            sup = int(round(cluster_support * min(1.0, frac)))
        cat = str(c.get("category") or "").upper().strip()
        cat = cat if cat in CATS else "VAGUE"
        quotes = [dict(quote=p["quote"], message_ids=list(p["message_ids"])[:3]) for p in pool if p.get("quote_ok")]
        out.append(dict(name=str(c["name"])[:80], definition=str(c["definition"])[:500], category=cat,
                        support_batches=sup, n_raw=len(cluster_members),
                        source_names=sorted({p["name"] for p in pool})[:15], quotes=quotes[:5]))
    return out, None


# ------------------------------------------------------------------ 4. near-duplicate removal
PAIR_USER = """Two candidate properties of chat messages:

A. {an}: {ad}
B. {bn}: {bd}

Are A and B the SAME property, i.e. would a careful annotator give the same yes/no answer for A and for B on \
nearly every message (more than 9 in 10)? Related properties, opposites, and one being a clearly narrower case \
of the other are DIFFERENT.

Reply with one word: SAME or DIFFERENT."""


def pair_prompt(a, b):
    return [{"role": "user", "content": PAIR_USER.format(an=a["name"], ad=a["definition"],
                                                         bn=b["name"], bd=b["definition"])}]


def parse_same(reply):
    t = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).upper()
    i, j = t.find("SAME"), t.find("DIFFERENT")
    return i >= 0 and (j < 0 or i < j)


def candidate_pairs(E, thr=DEDUP_COS):
    """All (i, j, cos) with i < j and cos >= thr, most similar first. E rows must be L2-normalised."""
    if len(E) < 2:
        return []
    S = E @ E.T
    iu = np.triu_indices(len(E), 1)
    v = S[iu]
    keep = np.where(v >= thr)[0]
    pairs = [(int(iu[0][k]), int(iu[1][k]), float(v[k])) for k in keep]
    return sorted(pairs, key=lambda t: -t[2])


def greedy_fold(cands, pairs, same):
    """Fold near-duplicates. `same[k]` is the SAME/DIFFERENT verdict for pairs[k].
    Non-transitive: a pair is applied only if both members are still alive; the lower-support one is folded
    into the higher-support one (ties: lower index keeps). Returns (kept_cands, log)."""
    alive = [True] * len(cands)
    log = []
    for (i, j, cs), s in zip(pairs, same):
        entry = dict(a=cands[i]["name"], b=cands[j]["name"], cos=round(cs, 3), same=bool(s), action="kept_both")
        if s and alive[i] and alive[j]:
            keep, drop = (i, j) if cands[i]["support_batches"] >= cands[j]["support_batches"] else (j, i)
            k, d = cands[keep], cands[drop]
            k["support_batches"] += d["support_batches"]
            k["quotes"] = (k["quotes"] + d["quotes"])[:5]
            k.setdefault("absorbed", []).append(d["name"])
            alive[drop] = False
            entry["action"] = f"folded {d['name']} into {k['name']}"
        elif s:
            entry["action"] = "same but one already folded (not chained)"
        log.append(entry)
    return [c for c, a in zip(cands, alive) if a], log


def finalize(cands, max_cands=MAX_CANDS):
    cands = sorted(cands, key=lambda c: -c["support_batches"])
    n_before = len(cands)
    cands = cands[:max_cands]
    seen = collections.Counter()
    for i, c in enumerate(cands):
        base = re.sub(r"[^a-z0-9_]+", "_", c["name"].strip().lower()).strip("_") or "property"
        seen[base] += 1
        c["name"] = base if seen[base] == 1 else f"{base}_{seen[base]}"
        c["cid"] = f"c{i:03d}"
    return cands, n_before
