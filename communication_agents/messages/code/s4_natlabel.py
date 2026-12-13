#!/usr/bin/env python
"""Step 4a: natural labels, Qwen3-32B, one yes/no question per (semantic, message), TIGHT definition, r2 quote rule.

Splits (default): train, calib (test_marked_src is labelled in step 7 by s7_plant.py).
--splits test_unmarked (optional) gives step 6 a Qwen-label reference.
Work unit = (split, chunk of 1,000 messages) x all 30 semantics; task t of T does units with index % T == t.
Output: step4/natlabels/<split>/chunk_XXXX.jsonl, one row per message:
  mid, source, lab (30 ints, universe order), raw (30 x yes/no/unparsed), quote (30 str), reply (30 str).
Resumable: a finished chunk file is skipped.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import s4_common as S


def units(splits, limit=0):
    out = []
    for sp in splits:
        n = sum(1 for _ in open(os.path.join(S.SPLITS, f"{sp}.jsonl")))
        if limit: n = min(n, limit)
        for c in range(0, (n + S.CHUNK_MSGS - 1) // S.CHUNK_MSGS):
            out.append((sp, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--splits", default=",".join(S.NAT_SPLITS))
    ap.add_argument("--root", default=os.path.join(S.S4, "natlabels"))
    ap.add_argument("--limit_msgs", type=int, default=0, help="test run: first N messages per split")
    a = ap.parse_args()
    U = S.universe()
    allu = units(a.splits.split(","), a.limit_msgs)
    mine = [u for i, u in enumerate(allu) if i % a.ntasks == a.task]
    todo = [u for u in mine if not os.path.exists(S.natlabel_path(*u, root=a.root))]
    print(f"[nat] task {a.task}: {len(allu)} units total, {len(mine)} mine, {len(todo)} to do", flush=True)
    if not todo: return
    runner = S.Runner(C.QWEN, max_model_len=4096)
    stats, tp = [], os.path.join(C.HOME, "logs", "throughput", "step4")
    os.makedirs(tp, exist_ok=True)
    cache = {}
    for sp, c in todo:
        if sp not in cache:
            msgs = C.read_jsonl(os.path.join(S.SPLITS, f"{sp}.jsonl"))
            cache = {sp: msgs[:a.limit_msgs] if a.limit_msgs else msgs}
        msgs = cache[sp][c * S.CHUNK_MSGS:(c + 1) * S.CHUNK_MSGS]
        pairs = [(u, m["text"]) for m in msgs for u in U]
        labs, st = S.label_many(runner, pairs)
        st.update(split=sp, chunk=c); stats.append(st)
        rows = []
        for i, m in enumerate(msgs):
            L = labs[i * len(U):(i + 1) * len(U)]
            rows.append(dict(mid=m["id"], source=m["source"], lab=[d["label"] for d in L], raw=[d["raw_answer"] for d in L],
                             quote=[d["quote"] for d in L], reply=[d["reply"] for d in L]))
        p = S.natlabel_path(sp, c, root=a.root); os.makedirs(os.path.dirname(p), exist_ok=True)
        C.atomic_write_jsonl(p, rows)
        tot = sum(s["n"] for s in stats); sec = sum(s["seconds"] for s in stats)
        print(f"[nat] {sp} chunk {c}: {len(rows)} msgs, unparsed {sum(r.count('unparsed') for r in (x['raw'] for x in rows))}; "
              f"total {tot} prompts in {sec:.0f}s ({tot / max(sec, 1):.1f}/s)", flush=True)
        json.dump(dict(task=a.task, load_seconds=round(runner.load_seconds), prompts=tot, seconds=round(sec), chunks=stats),
                  open(os.path.join(tp, f"natlabel_task{a.task}{'_smoke' if a.limit_msgs else ''}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
