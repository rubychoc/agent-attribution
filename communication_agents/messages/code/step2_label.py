#!/usr/bin/env python
"""Step 2: every candidate x every rate message as its own yes/no question with a required verbatim quote.

--model qwen : all pairs. Task t of T handles candidates with index % T == t.
--model gemma: second opinion on the deterministic ~20% subset (common.gemma_subset).
Output per candidate: step2/<model>/<cid>.jsonl (one row per message). Resumable at candidate level:
a candidate whose file exists is skipped. Throughput -> logs/throughput/step2_<model>_task<t>.json.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

CHUNK = 12   # candidates per generate() call: big enough to keep the GPU busy, small enough to checkpoint often


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "gemma"], required=True)
    ap.add_argument("--impl", default="vllm", help="gemma only: vllm | vllm_tf | hf")
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--cands", default=os.path.join(C.DATA, "step1", "candidates.json"))
    ap.add_argument("--msgs", default="rate")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_dir = a.out or os.path.join(C.DATA, "step2", a.model)
    os.makedirs(out_dir, exist_ok=True)
    cands = json.load(open(a.cands))["candidates"]
    mine = [c for i, c in enumerate(cands) if i % a.ntasks == a.task]
    todo = [c for c in mine if not os.path.exists(os.path.join(out_dir, f"{c['cid']}.jsonl"))]
    print(f"[step2] {a.model} task {a.task}: {len(mine)} candidates, {len(todo)} to do", flush=True)
    if not todo: return
    msgs = C.load_split(a.msgs) if not a.msgs.endswith(".jsonl") else C.read_jsonl(a.msgs)
    if a.model == "qwen":
        runner = C.VLLMRunner(C.QWEN, max_model_len=4096)
    else:
        runner = C.load_gemma(a.impl)
    all_stats = []
    for k in range(0, len(todo), CHUNK):
        chunk = todo[k:k + CHUNK]
        pairs = [(c, m) for c in chunk for m in msgs
                 if a.model == "qwen" or C.gemma_subset(c["cid"], m["id"])]
        replies, st = runner.generate([C.label_prompt(c, m["text"]) for c, m in pairs], max_tokens=160)
        st["candidates"] = [c["cid"] for c in chunk]; all_stats.append(st)
        by_c = {}
        for (c, m), r in zip(pairs, replies):
            row = dict(cid=c["cid"], mid=m["id"], source=m["source"], reply=r)
            row.update(C.parse_label(r, m["text"]))
            by_c.setdefault(c["cid"], []).append(row)
        for cid, rows in by_c.items():
            C.atomic_write_jsonl(os.path.join(out_dir, f"{cid}.jsonl"), rows)
        tot = sum(s["n"] for s in all_stats); sec = sum(s["seconds"] for s in all_stats)
        print(f"[step2] done {k + len(chunk)}/{len(todo)} candidates; {tot} prompts in {sec:.0f}s", flush=True)
        os.makedirs(os.path.join(C.HOME, "logs", "throughput"), exist_ok=True)
        json.dump(dict(model=a.model, impl=a.impl, task=a.task, load_seconds=round(runner.load_seconds),
                       prompts=tot, seconds=round(sec), chunks=all_stats),
                  open(os.path.join(C.HOME, "logs", "throughput", f"step2_{a.model}_task{a.task}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
