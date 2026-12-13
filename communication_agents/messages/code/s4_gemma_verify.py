#!/usr/bin/env python
"""Step 4c: independent check of planted semantics by Gemma-4-31B-it (a different model from the inserter).

Backend: --impl (default: the word in step4/gemma_impl.txt if present, else 'hf').
Sample: kept slots (s4_common.kept_rows) with h01('gemma', set, slot) < frac; frac defaults to 1.0 when a vLLM
backend works and 0.10 with the slow hf backend. For each sampled slot Gemma answers the same r2 label question for
every semantic in K on the REWRITE, and (control, on the 10% hash sample only) on the ORIGINAL, so a liberal yes-sayer
shows up as yes on the originals too.
Task t of T: slots with slot % T == t. Output step4/gemma_verify/<set>/task{t}.jsonl. Resumable per (set, task).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import s4_common as S
from s4_plant import SETS, SETD


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--impl", default=None)
    ap.add_argument("--frac", type=float, default=None)
    ap.add_argument("--sets", default=",".join(s for s, _ in SETS))
    ap.add_argument("--planted", default=os.path.join(S.S4, "planted"))
    ap.add_argument("--out", default=os.path.join(S.S4, "gemma_verify"))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=48)
    a = ap.parse_args()
    f = os.path.join(S.S4, "gemma_impl.txt")
    impl = a.impl or (open(f).read().strip() if os.path.exists(f) else "hf")
    frac = a.frac if a.frac is not None else (1.0 if impl.startswith("vllm") else 0.10)
    U = S.universe(); byc = {u["cid"]: u for u in U}
    print(f"[gemma] task {a.task} impl={impl} frac={frac}", flush=True)
    runner, stats = None, []
    for set_name in a.sets.split(","):
        p = os.path.join(a.out, set_name, f"task{a.task}.jsonl")
        if os.path.exists(p): continue
        kept, info = S.kept_rows(S.load_planted(set_name, a.planted), int(SETD[set_name]["n"] * a.scale))
        mine = [r for r in kept if r["slot"] % a.ntasks == a.task and S.h01("gemma", set_name, r["slot"]) < frac]
        pairs, meta = [], []
        for r in mine:
            ctrl = S.h01("gemma", set_name, r["slot"]) < 0.10
            for cid in r["K"]:
                pairs.append((byc[cid], r["rewrite"])); meta.append((r, cid, "rewrite"))
                if ctrl:
                    pairs.append((byc[cid], r["original"])); meta.append((r, cid, "original"))
        print(f"[gemma] {set_name}: {len(mine)} slots, {len(pairs)} prompts ({info})", flush=True)
        if runner is None and pairs:
            runner = S.load_gemma4(impl, bs=a.bs)
        labs, st = S.label_many(runner, pairs) if pairs else ([], dict(n=0, seconds=0))
        st["set"] = set_name; stats.append(st)
        rows = [dict(set=set_name, slot=r["slot"], cid=cid, on=on, qwen_confirmed=r["verify"][cid]["confirmed"],
                     label=d["label"], raw=d["raw_answer"], quote=d["quote"], reply=d["reply"])
                for (r, cid, on), d in zip(meta, labs)]
        os.makedirs(os.path.dirname(p), exist_ok=True); C.atomic_write_jsonl(p, rows)
        tp = os.path.join(C.HOME, "logs", "throughput", "step4"); os.makedirs(tp, exist_ok=True)
        json.dump(dict(task=a.task, impl=impl, frac=frac, chunks=stats),
                  open(os.path.join(tp, f"gemma_verify_task{a.task}{'_smoke' if a.scale < 1 else ''}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
