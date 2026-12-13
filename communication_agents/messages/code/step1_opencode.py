#!/usr/bin/env python
"""Step 1a: open coding over the discover split with Qwen3-32B (vLLM). One array task = one shard of batches.

Two passes over the 5,000 discover messages, each a different random order, in batches of 20
(2 x 250 = 500 batches). Task t of T takes batches b with b % T == t. Output: step1/raw/task{t}.jsonl,
one row per batch with the raw reply and the parsed properties (each with quote_ok against its message).
Resumable: a task whose output exists is skipped.
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def batches(msgs, size=20, passes=2, seed=11):
    out = []
    for p in range(passes):
        order = list(range(len(msgs)))
        random.Random(seed + p).shuffle(order)
        for i in range(0, len(order), size):
            out.append(dict(batch_id=len(out), pass_=p, idx=order[i:i + size]))
    return out


def attach(props, msgs_in_batch):
    rows = []
    for p in props or []:
        if not isinstance(p, dict) or not p.get("name") or not p.get("definition"):
            continue
        qm = p.get("quote_message")
        ok = False
        try:
            qm = int(qm)
            if 1 <= qm <= len(msgs_in_batch):
                ok = C.quote_in_message(p.get("quote", ""), msgs_in_batch[qm - 1]["text"])
        except (TypeError, ValueError):
            qm = None
        if not ok:  # quote may come from another listed message
            ok = any(C.quote_in_message(p.get("quote", ""), m["text"]) for m in msgs_in_batch)
        mids = []
        for k in p.get("messages") or []:
            try:
                k = int(k)
                if 1 <= k <= len(msgs_in_batch): mids.append(msgs_in_batch[k - 1]["id"])
            except (TypeError, ValueError):
                pass
        rows.append(dict(name=str(p["name"])[:80], definition=str(p["definition"])[:400],
                         quote=str(p.get("quote", ""))[:400], quote_ok=ok, message_ids=mids))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only this many batches (test run)")
    ap.add_argument("--out", default=os.path.join(C.DATA, "step1", "raw"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"task{a.task}.jsonl")
    if os.path.exists(path) and not a.limit:
        print(f"[skip] {path} exists"); return
    msgs = C.load_split("discover")
    bs = [b for b in batches(msgs) if b["batch_id"] % a.ntasks == a.task]
    if a.limit: bs = bs[:a.limit]
    runner = C.VLLMRunner(C.QWEN, max_model_len=20480)
    convs = [C.opencode_prompt([msgs[i] for i in b["idx"]]) for b in bs]
    texts, stats = runner.generate(convs, max_tokens=4096, temperature=0.0)
    rows, n_props, n_ok, n_fail = [], 0, 0, 0
    for b, t in zip(bs, texts):
        props = C.parse_json_array(t)
        if props is None: n_fail += 1
        att = attach(props, [msgs[i] for i in b["idx"]])
        n_props += len(att); n_ok += sum(r["quote_ok"] for r in att)
        rows.append(dict(batch_id=b["batch_id"], pass_=b["pass_"], message_ids=[msgs[i]["id"] for i in b["idx"]],
                         parse_failed=props is None, properties=att, raw=t))
    if not a.limit:
        C.atomic_write_jsonl(path, rows)
    else:
        C.atomic_write_jsonl(path.replace(".jsonl", f"_smoke{a.limit}.jsonl"), rows)
    stats.update(load_seconds=round(runner.load_seconds), batches=len(bs), parse_failed=n_fail,
                 properties=n_props, quotes_verbatim=n_ok)
    os.makedirs(os.path.join(C.HOME, "logs", "throughput"), exist_ok=True)
    json.dump(stats, open(os.path.join(C.HOME, "logs", "throughput", f"step1_task{a.task}{'_smoke' if a.limit else ''}.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
