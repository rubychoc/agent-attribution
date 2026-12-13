#!/usr/bin/env python
"""r2 step 0: add LMSYS-Chat-1M as a third source WITHOUT changing the existing WildChat/ShareGPT assignments.

Input: the gated dataset downloaded (local_dir, not the shared cache) to sources.LMSYS_DIR/data/*.parquet.
Filters: the step-0 filters of step0_pool.py (English via the LMSYS 'language' field + the same stopword /
Latin-script checks, 30-400 words, no code / pasted docs / templates), plus: drop every conversation with any
message flagged by openai_moderation; LMSYS redaction tags NAME_1, NAME_2, ... -> [NAME]; then the same PII scrub.
Dedupe: exact (normalised) duplicates inside LMSYS AND against every message already in the r1 pool; at most 3
messages share their first 12 words (counted together with the r1 pool).
Groups = conversation_id. discover and rate take ONE message per conversation; other splits take whole
conversations.

LMSYS quotas: discover 1,000, rate 1,000, calib 5,000, test_marked_src 5,000; the rest is shared 3:1 by
test_unmarked and train, capped so each reaches the plan's original target (180,000 / 60,000) together with the
r1 rows.

Output: D/data/splits/<split>.jsonl = the r1 rows unchanged (same ids) + the LMSYS rows (ids <split>_L<6 digits>).
        H/results/r2/step0_lmsys_counts.json, step0_lmsys_filter_stats.json, step0_lmsys_examples.txt
"""
import argparse, glob, json, os, random, re, sys, time
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step0_pool as P
import sources as V

QUOTA = dict(discover=1000, rate=1000, calib=5000, test_marked_src=5000)
FILL_TO = dict(test_unmarked=180000, train=60000)
ORDER = ["discover", "rate", "calib", "test_marked_src", "test_unmarked", "train"]
NAME_TAG = re.compile(r"\bNAME_\d+\b")


def load_lmsys(files, limit_rows=None, stats=None):
    import pyarrow.parquet as pq
    out = []
    for f in files:
        tb = pq.read_table(f, columns=["conversation_id", "conversation", "language", "openai_moderation"])
        ids, convs, langs = (tb.column(c).to_pylist() for c in ["conversation_id", "conversation", "language"])
        flagged = [[bool(x.get("flagged")) for x in (mods or [])] for mods in tb.column("openai_moderation").to_pylist()]
        for i in range(len(ids)):
            if limit_rows and i >= limit_rows: break
            stats["lmsys_conversations"] += 1
            if langs[i] != "English": stats["lm_drop_conv_language"] += 1; continue
            if any(flagged[i]): stats["lm_drop_conv_moderation_flagged"] += 1; continue
            for turn in convs[i] or []:
                if turn.get("role") != "user": continue
                txt = NAME_TAG.sub("[NAME]", (turn.get("content") or "").strip())
                r = P.reason_to_drop(txt)
                stats["lm_turn_" + (r or "kept")] += 1
                if r is None:
                    out.append(dict(source="lmsys", conv_id=ids[i], group="lm:" + ids[i], text=txt))
        print(f"[lmsys] {os.path.basename(f)} -> {len(out)} eligible turns so far", flush=True)
    return out


def existing_pool(splits_dir):
    rows = {}
    for name in ORDER:
        p = os.path.join(splits_dir, f"{name}.jsonl")
        rows[name] = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    return rows


def dedupe(items, old_rows, stats, seed):
    rng = random.Random(seed)
    rng.shuffle(items)
    seen, prefix_ct = set(), Counter()
    for r in (x for rs in old_rows.values() for x in rs):
        n = P.norm(r["text"]); seen.add(n); prefix_ct[" ".join(n.split()[:P.PREFIX_WORDS])] += 1
    out = []
    for it in items:
        n = P.norm(it["text"])
        if n in seen: stats["lm_drop_exact_dup_or_in_r1_pool"] += 1; continue
        p = " ".join(n.split()[:P.PREFIX_WORDS])
        if prefix_ct[p] >= P.PREFIX_CAP: stats["lm_drop_prefix_template"] += 1; continue
        seen.add(n); prefix_ct[p] += 1; out.append(it)
    return out


def assign(items, old_rows, seed, quota=QUOTA, fill_to=FILL_TO):
    rng = random.Random(seed + 1)
    groups = defaultdict(list)
    for it in items: groups[it["group"]].append(it)
    keys = list(groups); rng.shuffle(keys)
    sp = {n: [] for n in ORDER}
    i, discarded = 0, 0
    for name in ("discover", "rate"):
        while i < len(keys) and len(sp[name]) < quota[name]:
            g = groups[keys[i]]; i += 1
            sp[name].append(rng.choice(g)); discarded += len(g) - 1
    for name in ("calib", "test_marked_src"):
        while i < len(keys) and len(sp[name]) < quota[name]:
            sp[name].extend(groups[keys[i]]); i += 1
    rest = keys[i:]
    avail = sum(len(groups[k]) for k in rest)
    need = {n: max(0, fill_to[n] - len(old_rows.get(n, []))) for n in fill_to}
    if avail < sum(need.values()):
        need["test_unmarked"] = int(avail * 0.75); need["train"] = avail - need["test_unmarked"]
    j = 0
    for name in ("test_unmarked", "train"):
        while j < len(rest) and len(sp[name]) < need[name]:
            sp[name].extend(groups[rest[j]]); j += 1
    for name in ORDER:
        rng.shuffle(sp[name])
        for k, it in enumerate(sp[name]):
            it["id"] = f"{name}_L{k:06d}"; it["n_words"] = len(it["text"].split())
    info = dict(lmsys_groups=len(keys), lmsys_turns=len(items), discarded_from_one_per_conv=discarded,
                available_after_fixed=avail, lmsys_targets_test_train=need, unused_groups=len(rest) - j)
    return sp, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="one parquet, 20k rows, writes to a scratch dir")
    ap.add_argument("--out", default=V.SPLITS_R2)
    ap.add_argument("--res", default=V.RESR2)
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()
    t0 = time.time(); stats = Counter()
    files = sorted(glob.glob(os.path.join(V.LMSYS_DIR, "data", "*.parquet")))
    assert len(files) == 6, f"expected 6 LMSYS parquets, found {len(files)}"
    old = existing_pool(os.path.join(V.DATA, "data", "splits"))
    assert len(old["rate"]) == 2000 and len(old["discover"]) == 5000, "r1 pool not found"
    if a.test:
        items = load_lmsys(files[:1], limit_rows=20000, stats=stats)
        quota = {k: max(5, v // 100) for k, v in QUOTA.items()}
        fill = {k: len(old[k]) + 300 for k in FILL_TO}
    else:
        items = load_lmsys(files, stats=stats); quota, fill = QUOTA, FILL_TO
    items = dedupe(items, old, stats, a.seed)
    for it in items: it["text"] = P.scrub(it["text"])
    stats["lm_pool_after_dedupe"] = len(items)
    sp, info = assign(items, old, a.seed, quota, fill)
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.res, exist_ok=True)
    counts = {}
    for name in ORDER:
        rows = old[name] + sp[name]
        ids = [r["id"] for r in rows]; assert len(ids) == len(set(ids)), f"id clash in {name}"
        P_ = os.path.join(a.out, f"{name}.jsonl")
        with open(P_ + ".tmp", "w") as fh:
            for r in rows: fh.write(json.dumps(r) + "\n")
        os.replace(P_ + ".tmp", P_)
        counts[name] = dict(total=len(rows), **Counter(r["source"] for r in rows))
    seen = {}
    for name in ORDER:
        for r in old[name] + sp[name]:
            assert seen.setdefault(r["group"], name) == name, f"group leak {r['group']}"
    counts["_info"] = info; counts["_seconds"] = round(time.time() - t0, 1)
    sfx = "_test" if a.test else ""
    json.dump(counts, open(os.path.join(a.res, f"step0_lmsys_counts{sfx}.json"), "w"), indent=1)
    json.dump(dict(stats), open(os.path.join(a.res, f"step0_lmsys_filter_stats{sfx}.json"), "w"), indent=1)
    rng = random.Random(a.seed + 7)
    pool = [it for s in sp.values() for it in s]
    with open(os.path.join(a.res, f"step0_lmsys_examples{sfx}.txt"), "w") as fh:
        for k, it in enumerate(rng.sample(pool, min(50, len(pool)))):
            fh.write(f"===== lmsys #{k+1}  [{it['id']}, {it['n_words']} words] =====\n{it['text']}\n\n")
    print(json.dumps(counts, indent=1)); print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main()
