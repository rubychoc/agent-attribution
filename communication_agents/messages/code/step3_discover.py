#!/usr/bin/env python
"""r2 step 1a: targeted discovery of COMMON writing semantics (Qwen3-32B, vLLM). One array task = one shard.

Messages: 1,000 per source from discover_r2 (all of ShareGPT's 1,000 and LMSYS's 1,000, a fixed random 1,000 of
WildChat's 4,000). PASSES random orders of the 3,000, cut into batches of 20 (each batch mixes the sources).
The prompt asks for properties present in about 4-7 of the 20 messages and lists the 150 r1 candidate names as
already known. Each raw property keeps its claimed message list (claimed_frac = how many of the 20 it says).
Output: step3_discover/raw/task{t}.jsonl. Resumable (a task whose file exists is skipped). Exits non-zero if more
than 30% of replies cannot be parsed, which stops the chain.
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import sources as V
import step1_opencode as S1

PASSES, BATCH, PER_SOURCE = 3, 20, 1000


def pick_messages(msgs, seed=31):
    by = {s: [m for m in msgs if m["source"] == s] for s in V.SOURCES}
    out = []
    for s in V.SOURCES:
        pool = sorted(by[s], key=lambda m: m["id"])
        out += pool if len(pool) <= PER_SOURCE else random.Random(seed).sample(pool, PER_SOURCE)
    return out


def batches(n, size=BATCH, passes=PASSES, seed=41):
    out = []
    for p in range(passes):
        order = list(range(n)); random.Random(seed + p).shuffle(order)
        for i in range(0, len(order) - size + 1, size):
            out.append(dict(batch_id=len(out), pass_=p, idx=order[i:i + size]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(V.S1R2, "raw"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"task{a.task}.jsonl")
    if os.path.exists(path) and not a.limit:
        print(f"[skip] {path} exists"); return
    msgs = pick_messages(V.load_split_r2("discover"))
    known = [c["name"] for c in json.load(open(os.path.join(C.DATA, "step1", "candidates.json")))["candidates"]]
    bs = [b for b in batches(len(msgs)) if b["batch_id"] % a.ntasks == a.task]
    if a.limit: bs = bs[:a.limit]
    print(f"[discover] task {a.task}: {len(bs)} batches over {len(msgs)} messages", flush=True)
    runner = C.VLLMRunner(C.QWEN, max_model_len=20480)
    texts, stats = runner.generate([V.discover_prompt([msgs[i] for i in b["idx"]], known) for b in bs],
                                   max_tokens=4096, temperature=0.0)
    rows, n_fail, n_props = [], 0, 0
    for b, t in zip(bs, texts):
        props = C.parse_json_array(t)
        n_fail += props is None
        inb = [msgs[i] for i in b["idx"]]
        att = S1.attach(props, inb)
        for p in att:
            p["claimed_frac"] = round(len(p["message_ids"]) / len(inb), 3)
        n_props += len(att)
        rows.append(dict(batch_id=b["batch_id"], pass_=b["pass_"], message_ids=[m["id"] for m in inb],
                         sources=[m["source"] for m in inb], parse_failed=props is None, properties=att, raw=t))
    out = path if not a.limit else path.replace(".jsonl", f"_smoke{a.limit}.jsonl")
    C.atomic_write_jsonl(out, rows)
    stats.update(load_seconds=round(runner.load_seconds), batches=len(bs), parse_failed=n_fail, properties=n_props)
    os.makedirs(os.path.join(C.HOME, "logs", "throughput", "r2"), exist_ok=True)
    json.dump(stats, open(os.path.join(C.HOME, "logs", "throughput", "r2", f"discover_task{a.task}.json"), "w"), indent=1)
    print(json.dumps(stats))
    if n_fail > 0.3 * len(bs):
        sys.exit(f"too many unparsable replies: {n_fail}/{len(bs)}")


if __name__ == "__main__":
    main()
