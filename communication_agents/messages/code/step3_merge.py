#!/usr/bin/env python
"""r2 step 1b: merge the targeted-discovery properties, drop the ones that repeat a r1 candidate, then tighten
the definitions of (a) every r1 candidate with pooled r1 rate 4-35% and (b) every round-2 candidate.

Merge = the round-1 merge_lib pipeline (Qwen WRITING/TASK/TOPIC/VAGUE class per raw property, MiniLM
clustering at cosine distance 0.35, support >= 3 distinct batches, one "Yes if ... No if ..." definition per
cluster, near-duplicates folded only after a pairwise SAME check at cosine >= 0.80).
Extra r2 filters:
  - raw properties whose claimed message list covers < 2 or > 11 of the 20 messages are dropped before
    clustering (the prompt asked for ~4-7 of 20; this only removes clear misses);
  - a round-2 candidate is dropped if a pairwise SAME check says it repeats any of the 150 r1 candidates
    (pairs with cosine >= 0.80 are checked);
  - at most MAX_NEW round-2 candidates, by support.
Tightening: Qwen (thinking on) rewrites each definition into a stricter yes/no test with edge-case rulings,
keeping the original alongside. For r1 candidates the prompt shows up to 5 messages where Qwen and Gemma
disagreed in r1 (rate split, WildChat/ShareGPT only), so the LMSYS third of the r2 rate split is untouched by
this step and its kappa is a clean check. A reply that cannot be parsed is retried once without thinking;
if it still fails the original definition is used (tighten_ok = false).
Outputs: D/step3_discover/candidates_r2.json, H/results/r2/candidates_r2.{json,md}, D/step3_discover/merge_debug/*.
"""
import collections, csv, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import sources as V
import merge_lib as M

FRAC_MIN, FRAC_MAX = 0.10, 0.55       # claimed share of the 20 messages, inclusive (2..11 of 20)
OLD_RATE_MIN, OLD_RATE_MAX = 0.04, 0.35
MAX_NEW = 120
N_DISAGREE = 5


def load_raw(raw_dir):
    import glob
    raw = []
    for f in sorted(glob.glob(os.path.join(raw_dir, "task*.jsonl"))):
        if "_smoke" in f: continue
        for row in C.read_jsonl(f):
            for p in row["properties"]:
                p["batch_id"] = row["batch_id"]; p["mid"] = len(raw); raw.append(p)
    return raw


def old_inputs(data=C.DATA, home=C.HOME):
    cands = json.load(open(os.path.join(data, "step1", "candidates.json")))["candidates"]
    rates = {r["cid"]: r for r in csv.DictReader(open(os.path.join(home, "results", "rates.csv")))}
    return cands, rates


def disagreements(cid, data=C.DATA, n=N_DISAGREE, seed=0):
    """Up to n r1 messages where Qwen and Gemma disagreed (mix of both directions), and the two yes-rates."""
    qp, gp = (os.path.join(data, "step2", m, f"{cid}.jsonl") for m in ("qwen", "gemma"))
    if not (os.path.exists(qp) and os.path.exists(gp)):
        return [], None, None
    q = {r["mid"]: r for r in C.read_jsonl(qp)}; g = {r["mid"]: r for r in C.read_jsonl(gp)}
    common_ids = sorted(m for m in g if m in q)
    if not common_ids:
        return [], None, None
    text = {m["id"]: m["text"] for m in C.load_split("rate", data)}
    ra = sum(q[m]["label"] for m in common_ids) / len(common_ids)
    rb = sum(g[m]["label"] for m in common_ids) / len(common_ids)
    a_only = [m for m in common_ids if q[m]["label"] == 1 and g[m]["label"] == 0]
    b_only = [m for m in common_ids if q[m]["label"] == 0 and g[m]["label"] == 1]
    rng = random.Random(seed)
    na = min(len(a_only), max(1, n // 3) if b_only else n)
    pick = rng.sample(a_only, na) + rng.sample(b_only, min(len(b_only), n - na))
    out = [dict(text=text[m], who_yes="A" if q[m]["label"] else "B",
                quote=(q[m] if q[m]["label"] else g[m])["quote"]) for m in pick]
    return out, ra, rb


def merge_new(runner, embed, raw, old_cands, dbg, log):
    """Returns (new_candidates, info). embed(list_of_str) -> L2-normalised np.array."""
    stats = {}
    keep_raw = [p for p in raw if FRAC_MIN <= p.get("claimed_frac", 0) <= FRAC_MAX]
    log["raw"] = len(raw); log["raw_frac_ok"] = len(keep_raw)
    log["raw_frac_hist"] = dict(collections.Counter(round(p.get("claimed_frac", 0) * 20) for p in raw))
    reps, stats["classify"] = runner.generate([M.classify_prompt(p) for p in keep_raw], max_tokens=6)
    for p, r in zip(keep_raw, reps):
        p["category"] = M.parse_category(r) or "VAGUE"
    C.atomic_write_jsonl(os.path.join(dbg, "raw_classes.jsonl"),
                         [dict(mid=p["mid"], batch_id=p["batch_id"], name=p["name"], definition=p["definition"],
                               claimed_frac=p.get("claimed_frac"), category=p["category"]) for p in keep_raw])
    log["raw_categories"] = dict(collections.Counter(p["category"] for p in keep_raw))
    writing = [p for p in keep_raw if p["category"] == "WRITING"]
    assert len(writing) >= 20, f"only {len(writing)} WRITING properties"
    E = embed([f"{p['name'].replace('_', ' ')}: {p['definition']}" for p in writing])
    lab = M.cluster_labels(E, M.CLUSTER_DIST)
    clusters, support = M.group_clusters(writing, lab)
    kept = sorted([l for l in clusters if support[l] >= M.MIN_SUPPORT], key=lambda l: -support[l])
    log["clusters"] = len(clusters); log["clusters_kept"] = len(kept)
    rng = random.Random(0)
    convs, shown = [], []
    for l in kept:
        ms = clusters[l]
        s = ms if len(ms) <= M.MAX_MEMBERS_SHOWN else rng.sample(ms, M.MAX_MEMBERS_SHOWN)
        convs.append(M.merge_prompt(s)); shown.append(s)
    reps, stats["merge"] = runner.generate(convs, max_tokens=1024) if convs else ([], {})
    merged, dropped = [], []
    with open(os.path.join(dbg, "merge_replies.jsonl"), "w") as fh:
        for l, s, r in zip(kept, shown, reps):
            fh.write(json.dumps(dict(cluster=l, support=support[l], reply=r)) + "\n")
            cs, prob = M.parse_merge(r, clusters[l], s, support[l], C.parse_json_array)
            if prob: dropped.append(dict(stage="merge", reason=prob, cluster=l))
            for c in cs:
                c["cluster"] = l
                c["mean_claimed_frac"] = round(sum(p.get("claimed_frac", 0) for p in clusters[l]) / len(clusters[l]), 3)
                if c["category"] != "WRITING" or c["support_batches"] < M.MIN_SUPPORT:
                    dropped.append(dict(stage="merge", reason=f"category {c['category']} / support {c['support_batches']}",
                                        name=c["name"], definition=c["definition"]))
                else:
                    merged.append(c)
    log["after_merge"] = len(merged)
    merged.sort(key=lambda c: -c["support_batches"])
    E2 = embed([f"{c['name'].replace('_', ' ')}: {c['definition']}" for c in merged])
    pairs = M.candidate_pairs(E2, M.DEDUP_COS)
    if pairs:
        reps, stats["dedup"] = runner.generate([M.pair_prompt(merged[i], merged[j]) for i, j, _ in pairs], max_tokens=6)
        same = [M.parse_same(r) for r in reps]
    else:
        same = []
    merged, dlog = M.greedy_fold(merged, pairs, same)
    log["after_fold"] = len(merged)
    # against the 150 r1 candidates
    Eo = embed([f"{c['name'].replace('_', ' ')}: {c['definition']}" for c in old_cands])
    E3 = embed([f"{c['name'].replace('_', ' ')}: {c['definition']}" for c in merged])
    S = E3 @ Eo.T if len(merged) else None
    xpairs = [(i, j, float(S[i, j])) for i in range(len(merged)) for j in range(len(old_cands))
              if S[i, j] >= M.DEDUP_COS] if S is not None else []
    if xpairs:
        reps, stats["dedup_vs_r1"] = runner.generate([M.pair_prompt(merged[i], old_cands[j]) for i, j, _ in xpairs],
                                                     max_tokens=6)
        xsame = [M.parse_same(r) for r in reps]
    else:
        xsame = []
    rep_of = {}
    xlog = []
    for (i, j, cs), s in zip(xpairs, xsame):
        xlog.append(dict(new=merged[i]["name"], r1=old_cands[j]["name"], r1_cid=old_cands[j]["cid"],
                         cos=round(cs, 3), same=bool(s)))
        if s: rep_of.setdefault(i, old_cands[j]["cid"])
    for i, c in enumerate(merged):
        c["nearest_r1"] = None if S is None else old_cands[int(S[i].argmax())]["cid"]
        c["nearest_r1_cos"] = None if S is None else round(float(S[i].max()), 3)
    new = [c for i, c in enumerate(merged) if i not in rep_of]
    for i in rep_of:
        dropped.append(dict(stage="repeats_r1", name=merged[i]["name"], definition=merged[i]["definition"],
                            r1_cid=rep_of[i]))
    log["repeats_r1"] = len(rep_of); log["new_before_cap"] = len(new)
    new = sorted(new, key=lambda c: -c["support_batches"])[:MAX_NEW]
    log["new_kept"] = len(new)
    json.dump(dict(dedup_log=dlog, vs_r1_log=xlog, dropped=dropped), open(os.path.join(dbg, "dedup_and_drops.json"), "w"), indent=1)
    return new, stats


def tighten_all(runner, items):
    """items: list of dict(name, definition, evidence). Sets definition_tight / tighten_ok / tighten_mode."""
    stats = {}
    prompts = [V.tighten_prompt(it["name"], it["definition"], it["evidence"]) for it in items]
    runner.enable_thinking = True
    reps, stats["tighten_think"] = runner.generate(prompts, max_tokens=8192, temperature=0.6)
    runner.enable_thinking = False
    for it, r in zip(items, reps):
        it["tighten_reply"] = r[-3000:]
        d = V.parse_tighten(r)
        it["definition_tight"], it["tighten_ok"], it["tighten_mode"] = d, d is not None, "think"
    retry = [it for it in items if not it["tighten_ok"]]
    if retry:
        reps, stats["tighten_retry"] = runner.generate(
            [V.tighten_prompt(it["name"], it["definition"], it["evidence"]) for it in retry], max_tokens=600)
        for it, r in zip(retry, reps):
            d = V.parse_tighten(r)
            it["tighten_reply_retry"] = r[-2000:]
            it["definition_tight"], it["tighten_ok"], it["tighten_mode"] = (d, True, "no_think") if d else (it["definition"], False, "original")
    return stats


def build(runner, embed, raw, old_cands, old_rates, disagree_fn, dbg):
    log = {}
    new, stats = merge_new(runner, embed, raw, old_cands, dbg, log)
    items = []
    for c in old_cands:
        r = old_rates.get(c["cid"])
        if not r or not (OLD_RATE_MIN <= float(r["rate_all"]) <= OLD_RATE_MAX): continue
        dis, ra, rb = disagree_fn(c["cid"])
        items.append(dict(cid=c["cid"] + "t", origin="r1", r1_cid=c["cid"], name=c["name"],
                          definition=c["definition"], support_batches=c.get("support_batches"),
                          r1_rate_all=float(r["rate_all"]), r1_kappa=float(r["kappa"]) if r.get("kappa") not in (None, "", "nan") else None,
                          r1_gemma_rate=float(r["gemma_rate"]) if r.get("gemma_rate") not in (None, "", "nan") else None,
                          evidence=V.tighten_evidence(disagreements=dis, rate_a=ra, rate_b=rb), quotes=c.get("quotes", [])[:3]))
    for k, c in enumerate(new):
        items.append(dict(cid=f"n{k:03d}", origin="new", name=c["name"], definition=c["definition"],
                          support_batches=c["support_batches"], mean_claimed_frac=c.get("mean_claimed_frac"),
                          nearest_r1=c.get("nearest_r1"), nearest_r1_cos=c.get("nearest_r1_cos"),
                          source_names=c.get("source_names"), quotes=c.get("quotes", [])[:5],
                          evidence=V.tighten_evidence(quotes=[q["quote"] for q in c.get("quotes", [])[:3]])))
    log["r1_to_tighten"] = sum(it["origin"] == "r1" for it in items); log["new"] = len(new)
    stats.update(tighten_all(runner, items))
    # final names: unique; tightened definition is the one that gets labelled
    seen = collections.Counter()
    out = []
    for it in items:
        base = it["name"]; seen[base] += 1
        name = base if seen[base] == 1 else f"{base}_{seen[base]}"
        out.append(dict(cid=it["cid"], name=name, definition=it["definition_tight"], definition_orig=it["definition"],
                        tighten_ok=it["tighten_ok"], tighten_mode=it["tighten_mode"],
                        **{k: it[k] for k in ("origin", "r1_cid", "support_batches", "r1_rate_all", "r1_kappa",
                                              "r1_gemma_rate", "mean_claimed_frac", "nearest_r1", "nearest_r1_cos",
                                              "source_names", "quotes") if k in it}))
    C.atomic_write_jsonl(os.path.join(dbg, "tighten_replies.jsonl"),
                         [dict(cid=it["cid"], evidence=it["evidence"], reply=it.get("tighten_reply"),
                               retry=it.get("tighten_reply_retry")) for it in items])
    log["tighten_failed"] = sum(not it["tighten_ok"] for it in items)
    return out, log, stats


def write_md(path, cands, log):
    with open(path, "w") as fh:
        fh.write("# r2 candidates: tightened r1 candidates + round-2 common-semantics candidates\n\n")
        fh.write("Counts: " + json.dumps(log) + "\n\n")
        fh.write("The TIGHT definition is the one labelled in r2; the original is kept for comparison.\n\n")
        for c in cands:
            extra = (f"r1 rate {100*c['r1_rate_all']:.1f}%, r1 kappa {c['r1_kappa']}, r1 Gemma rate {c['r1_gemma_rate']}"
                     if c["origin"] == "r1" else
                     f"support {c['support_batches']} batches, mean claimed share {c.get('mean_claimed_frac')}, "
                     f"nearest r1 {c.get('nearest_r1')} (cos {c.get('nearest_r1_cos')})")
            fh.write(f"## {c['cid']} {c['name']} ({c['origin']}; {extra}; tighten {c['tighten_mode']})\n\n"
                     f"- TIGHT: {c['definition']}\n- ORIGINAL: {c['definition_orig']}\n")
            for q in (c.get("quotes") or [])[:2]:
                fh.write(f"- quote: \"{q['quote'] if isinstance(q, dict) else q}\"\n")
            fh.write("\n")


def main():
    t0 = time.time()
    dbg = os.path.join(V.S1R2, "merge_debug"); os.makedirs(dbg, exist_ok=True); os.makedirs(V.RESR2, exist_ok=True)
    raw = load_raw(os.path.join(V.S1R2, "raw"))
    print(f"[r2merge] {len(raw)} raw properties", flush=True)
    assert len(raw) > 200, "too few raw properties - discovery failed?"
    old_cands, old_rates = old_inputs()
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    embed = lambda xs: st.encode(xs, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    runner = C.VLLMRunner(C.QWEN, max_model_len=16384)
    cands, log, stats = build(runner, embed, raw, old_cands, old_rates, disagreements, dbg)
    out = dict(version="r2", candidates=cands, log=log,
               params=dict(FRAC_MIN=FRAC_MIN, FRAC_MAX=FRAC_MAX, OLD_RATE_MIN=OLD_RATE_MIN, OLD_RATE_MAX=OLD_RATE_MAX,
                           MAX_NEW=MAX_NEW, CLUSTER_DIST=M.CLUSTER_DIST, MIN_SUPPORT=M.MIN_SUPPORT, DEDUP_COS=M.DEDUP_COS),
               seconds=round(time.time() - t0))
    for p in (os.path.join(V.S1R2, "candidates_r2.json"), os.path.join(V.RESR2, "candidates_r2.json")):
        json.dump(out, open(p, "w"), indent=1)
    write_md(os.path.join(V.RESR2, "candidates_r2.md"), cands, log)
    os.makedirs(os.path.join(C.HOME, "logs", "throughput", "r2"), exist_ok=True)
    json.dump(dict(stats=stats, log=log, seconds=round(time.time() - t0)),
              open(os.path.join(C.HOME, "logs", "throughput", "r2", "merge_tighten.json"), "w"), indent=1)
    print(f"[r2merge] {json.dumps(log)}; {len(cands)} candidates in {time.time() - t0:.0f}s")
    assert sum(c["tighten_ok"] for c in cands) >= 0.7 * len(cands), "tightening failed on > 30% of candidates"


if __name__ == "__main__":
    main()
