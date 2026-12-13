#!/usr/bin/env python
"""Step 1b (discovery round 1): merge the raw open-coding properties into up to 150 candidates.

See merge_lib.py for the pipeline.
Outputs:
  D/step1/candidates.json, H/results/candidates.json, H/results/candidates.md      (one entry per candidate, with category)
  D/step1/merge_debug/raw_classes.jsonl   every raw property with its WRITING/TASK/TOPIC/VAGUE class
  D/step1/merge_debug/clusters.json       kept clusters: member names, support
  D/step1/merge_debug/merge_replies.jsonl Qwen's raw reply per cluster
  D/step1/merge_debug/dedup_log.json      every checked pair: cosine, SAME/DIFFERENT, action
  H/results/candidates_dropped.md         what was dropped at each stage and why
"""
import json, glob, os, random, sys, collections, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import merge_lib as M


def load_raw():
    raw = []
    for f in sorted(glob.glob(os.path.join(C.DATA, "step1", "raw", "task*.jsonl"))):
        if "_smoke" in f: continue
        for row in C.read_jsonl(f):
            for p in row["properties"]:
                p["batch_id"] = row["batch_id"]; p["mid"] = len(raw); raw.append(p)
    return raw


def main():
    t0 = time.time()
    dbg = os.path.join(C.DATA, "step1", "merge_debug"); os.makedirs(dbg, exist_ok=True)
    raw = load_raw()
    print(f"[merge] {len(raw)} raw properties", flush=True)
    assert len(raw) > 200, "too few raw properties - step 1a failed?"

    # embed every raw property BEFORE vLLM takes the GPU; the encoder then moves to CPU
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    E_raw = emb.encode([f"{p['name'].replace('_', ' ')}: {p['definition']}" for p in raw], batch_size=256,
                       normalize_embeddings=True, show_progress_bar=False)
    emb = emb.to("cpu")
    import torch; torch.cuda.empty_cache()

    runner = C.VLLMRunner(C.QWEN, max_model_len=16384)
    stats = {}

    # 1. classify every raw property
    reps, stats["classify"] = runner.generate([M.classify_prompt(p) for p in raw], max_tokens=6)
    for p, r in zip(raw, reps):
        p["category"] = M.parse_category(r) or "VAGUE"
    C.atomic_write_jsonl(os.path.join(dbg, "raw_classes.jsonl"),
                         [dict(mid=p["mid"], batch_id=p["batch_id"], name=p["name"], definition=p["definition"],
                               category=p["category"]) for p in raw])
    cat_counts = collections.Counter(p["category"] for p in raw)
    print(f"[merge] raw categories: {dict(cat_counts)}", flush=True)
    writing = [p for p in raw if p["category"] == "WRITING"]
    assert len(writing) > 100, f"only {len(writing)} WRITING properties - classifier broken?"

    # 2. cluster WRITING properties
    E = E_raw[[p["mid"] for p in writing]]
    lab = M.cluster_labels(E, M.CLUSTER_DIST)
    clusters, support = M.group_clusters(writing, lab)
    kept = sorted([l for l in clusters if support[l] >= M.MIN_SUPPORT], key=lambda l: -support[l])
    print(f"[merge] {len(clusters)} clusters of WRITING properties, {len(kept)} with support >= {M.MIN_SUPPORT}",
          flush=True)
    json.dump([dict(cluster=l, support=support[l], n=len(clusters[l]),
                    names=collections.Counter(p["name"] for p in clusters[l]).most_common(20)) for l in kept],
              open(os.path.join(dbg, "clusters.json"), "w"), indent=1)

    # 3. one definition per cluster
    rng = random.Random(0)
    convs, shown = [], []
    for l in kept:
        ms = clusters[l]
        s = ms if len(ms) <= M.MAX_MEMBERS_SHOWN else rng.sample(ms, M.MAX_MEMBERS_SHOWN)
        convs.append(M.merge_prompt(s)); shown.append(s)
    reps, stats["merge"] = runner.generate(convs, max_tokens=1024)
    merged, dropped_merge = [], []
    with open(os.path.join(dbg, "merge_replies.jsonl"), "w") as fh:
        for l, s, r in zip(kept, shown, reps):
            fh.write(json.dumps(dict(cluster=l, support=support[l], reply=r)) + "\n")
            cs, prob = M.parse_merge(r, clusters[l], s, support[l], C.parse_json_array)
            top = [n for n, _ in collections.Counter(p["name"] for p in clusters[l]).most_common(4)]
            if prob:
                dropped_merge.append(dict(stage="merge", reason=prob, cluster=l, support=support[l], top_names=top))
            for c in cs:
                c["cluster"] = l
                if c["category"] != "WRITING":
                    dropped_merge.append(dict(stage="merge", reason=f"category {c['category']}", cluster=l,
                                              support=c["support_batches"], name=c["name"],
                                              definition=c["definition"], top_names=top))
                elif c["support_batches"] < M.MIN_SUPPORT:
                    dropped_merge.append(dict(stage="merge", reason="support < MIN_SUPPORT after split", cluster=l,
                                              support=c["support_batches"], name=c["name"],
                                              definition=c["definition"], top_names=top))
                else:
                    merged.append(c)
    print(f"[merge] {len(merged)} WRITING definitions from {len(kept)} clusters; {len(dropped_merge)} dropped",
          flush=True)

    # 4. near-duplicate removal (cosine >= DEDUP_COS, then pairwise SAME/DIFFERENT)
    merged.sort(key=lambda c: -c["support_batches"])
    E2 = emb.encode([f"{c['name'].replace('_', ' ')}: {c['definition']}" for c in merged], batch_size=256,
                    normalize_embeddings=True, show_progress_bar=False, device="cpu")
    del emb
    pairs = M.candidate_pairs(E2, M.DEDUP_COS)
    if pairs:
        reps, stats["dedup"] = runner.generate([M.pair_prompt(merged[i], merged[j]) for i, j, _ in pairs],
                                               max_tokens=6)
        same = [M.parse_same(r) for r in reps]
    else:
        same = []
    n_merged = len(merged)
    merged, dedup_log = M.greedy_fold(merged, pairs, same)
    json.dump(dedup_log, open(os.path.join(dbg, "dedup_log.json"), "w"), indent=1)
    print(f"[merge] dedup: {len(pairs)} pairs with cos >= {M.DEDUP_COS}, {sum(same)} judged SAME, "
          f"{n_merged - len(merged)} folded, {len(merged)} left", flush=True)

    # 5. cap
    merged, n_before_cap = M.finalize(merged, M.MAX_CANDS)
    out = dict(version="r1", candidates=merged, n_raw=len(raw), raw_categories=dict(cat_counts),
               n_writing=len(writing), n_clusters=len(clusters), n_clusters_kept=len(kept),
               n_after_merge=n_merged, n_before_cap=n_before_cap, dedup_pairs=len(pairs),
               dedup_same=int(sum(same)), params=dict(CLUSTER_DIST=M.CLUSTER_DIST, MIN_SUPPORT=M.MIN_SUPPORT,
               MAX_CANDS=M.MAX_CANDS, DEDUP_COS=M.DEDUP_COS), dropped_merge=dropped_merge,
               seconds=round(time.time() - t0))
    os.makedirs(os.path.join(C.HOME, "results"), exist_ok=True)
    for p in (os.path.join(C.DATA, "step1", "candidates.json"), os.path.join(C.HOME, "results", "candidates.json")):
        json.dump(out, open(p, "w"), indent=1)

    with open(os.path.join(C.HOME, "results", "candidates.md"), "w") as fh:
        fh.write(f"# Candidate semantics from open coding (step 1, merge r1)\n\n"
                 f"{len(raw)} raw properties -> {len(writing)} classed WRITING ({dict(cat_counts)}) -> "
                 f"{len(clusters)} clusters (cosine distance {M.CLUSTER_DIST}) -> {len(kept)} with support >= "
                 f"{M.MIN_SUPPORT} batches -> {n_merged} WRITING definitions -> {n_before_cap} after near-duplicate "
                 f"removal ({len(pairs)} pairs with cos >= {M.DEDUP_COS} checked, {sum(same)} SAME) -> "
                 f"{len(merged)} kept (cap {M.MAX_CANDS}).\n\n"
                 "Support = number of distinct 20-message batches (out of 500) whose annotator proposed it. "
                 "Dropped items: candidates_dropped.md.\n\n")
        for c in merged:
            fh.write(f"## {c['cid']} {c['name']}  (support {c['support_batches']}, raw {c['n_raw']})\n\n"
                     f"{c['definition']}\n\n")
            if c.get("absorbed"): fh.write(f"Absorbed near-duplicates: {', '.join(c['absorbed'])}\n\n")
            fh.write(f"Raw names: {', '.join(c['source_names'])}\n\n")
            for q in c["quotes"][:3]: fh.write(f"> {q['quote']}  ({', '.join(q['message_ids'][:2])})\n\n")

    with open(os.path.join(C.HOME, "results", "candidates_dropped.md"), "w") as fh:
        fh.write("# What the step-1 merge (r1) dropped, and why\n\n## Stage 1: raw properties not classed WRITING\n\n")
        for cat in ("TASK", "TOPIC", "VAGUE"):
            ps = [p for p in raw if p["category"] == cat]
            top = collections.Counter(p["name"] for p in ps).most_common(40)
            fh.write(f"### {cat}: {len(ps)} raw properties\n\nMost common names: "
                     f"{', '.join(f'{n} ({k})' for n, k in top)}\n\n")
        fh.write("## Stage 3: clusters whose merged definition was not WRITING (or unparsable)\n\n")
        for d in dropped_merge:
            fh.write(f"- [{d['reason']}] {d.get('name', '-')} (support {d['support']}): {d.get('definition', '')} "
                     f"| raw: {', '.join(d['top_names'])}\n")
        fh.write("\n## Stage 4: near-duplicates folded\n\n")
        for e in dedup_log:
            if e["action"].startswith("folded"):
                fh.write(f"- cos {e['cos']}: {e['action']}\n")
        fh.write("\n## Stage 4: pairs checked and kept apart\n\n")
        for e in dedup_log:
            if not e["action"].startswith("folded"):
                fh.write(f"- cos {e['cos']}: {e['a']} vs {e['b']} ({e['action']})\n")
        if n_before_cap > len(merged):
            fh.write(f"\n## Stage 5: cap\n\n{n_before_cap - len(merged)} lowest-support candidates cut by the cap.\n")

    os.makedirs(os.path.join(C.HOME, "logs", "throughput"), exist_ok=True)
    json.dump(dict(stats=stats, load_seconds=round(runner.load_seconds), total_seconds=round(time.time() - t0)),
              open(os.path.join(C.HOME, "logs", "throughput", "step1_merge.json"), "w"), indent=1)
    print(f"[merge] wrote {len(merged)} candidates in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
