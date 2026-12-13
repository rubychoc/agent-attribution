#!/usr/bin/env python
"""r2 step 2: label every r2 candidate (tightened r1 + round-2 candidates) on the 3,000-message rate split (1,000 per source).

Same prompt as r1 (common.LABEL_USER, the TIGHT definition in the definition slot), same rule: label = 1 only if
the answer is yes AND the quote is found in the message (r2 quote check: all quote marks treated as one).
--model qwen : every pair; task t of T takes candidates with index % T == t.
--model gemma: the deterministic ~20% subset (common.gemma_subset), hf backend.
Output: step3_label/<model>/<cid>.jsonl. Resumable per candidate.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import sources as V

CHUNK = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "gemma"], required=True)
    ap.add_argument("--impl", default="hf")
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--cands", default=os.path.join(V.S1R2, "candidates_r2.json"))
    ap.add_argument("--msgs", default=os.path.join(V.SPLITS_R2, "rate.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit_msgs", type=int, default=0, help="test run: only the first N messages, no resume files")
    a = ap.parse_args()
    out_dir = a.out or os.path.join(V.S2R2, a.model)
    os.makedirs(out_dir, exist_ok=True)
    cands = json.load(open(a.cands))["candidates"]
    mine = [c for i, c in enumerate(cands) if i % a.ntasks == a.task]
    todo = [c for c in mine if not os.path.exists(os.path.join(out_dir, f"{c['cid']}.jsonl"))]
    print(f"[r2label] {a.model} task {a.task}: {len(mine)} candidates, {len(todo)} to do", flush=True)
    if not todo: return
    msgs = C.read_jsonl(a.msgs)
    if a.limit_msgs: msgs = msgs[:a.limit_msgs]
    runner = C.VLLMRunner(C.QWEN, max_model_len=4096) if a.model == "qwen" else C.load_gemma(a.impl)
    all_stats = []
    for k in range(0, len(todo), CHUNK):
        chunk = todo[k:k + CHUNK]
        pairs = [(c, m) for c in chunk for m in msgs if a.model == "qwen" or C.gemma_subset(c["cid"], m["id"])]
        replies, st = runner.generate([C.label_prompt(c, m["text"]) for c, m in pairs], max_tokens=160)
        st["candidates"] = [c["cid"] for c in chunk]; all_stats.append(st)
        by_c = {c["cid"]: [] for c in chunk}
        for (c, m), r in zip(pairs, replies):
            row = dict(cid=c["cid"], mid=m["id"], source=m["source"], reply=r)
            row.update(V.parse_label_r2(r, m["text"]))
            by_c[c["cid"]].append(row)
        for cid, rows in by_c.items():
            C.atomic_write_jsonl(os.path.join(out_dir, f"{cid}.jsonl"), rows)
        tot = sum(s["n"] for s in all_stats); sec = sum(s["seconds"] for s in all_stats)
        print(f"[r2label] done {k + len(chunk)}/{len(todo)} candidates; {tot} prompts in {sec:.0f}s", flush=True)
        os.makedirs(os.path.join(C.HOME, "logs", "throughput", "r2"), exist_ok=True)
        json.dump(dict(model=a.model, impl=a.impl, task=a.task, load_seconds=round(runner.load_seconds),
                       prompts=tot, seconds=round(sec), chunks=all_stats),
                  open(os.path.join(C.HOME, "logs", "throughput", "r2", f"label_{a.model}_task{a.task}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
