#!/usr/bin/env python
"""Step 4b: plant keys with Qwen3-32B, verify every planted semantic with Qwen, retry/redraw.

Sets (target counts are kept slots after verification; 4% extra slots are attempted):
  train         40,000 from split train,  k in {3,5,7,9} (slot % 4), a source message may be used up to 3 times
  calib_marked   5,000 from split calib,  k = 5, each source used once
  eval_k9/k7/k5  5,000 each from test_marked_src, each source used once across the three sets (NOT scored here)
Key K for a slot: k semantics drawn uniformly from the 30 (deterministic from set and slot).
Source message: among unused messages of this task's partition, the first of up to 300 random ones whose Qwen natural
labels for K are all 0; if none, the one with the fewest (recorded in already_present).
Attempts per slot: 1 = source A; 2 = A again with the missing semantics named; 3 = another source B; 4 = B with feedback.
A semantic is confirmed if Qwen (r2 instrument, TIGHT definition) says yes on the rewrite with a quote found in the
rewrite and NOT in the original (unless the original already had it). A slot is kept at its first attempt where all of
K are confirmed; otherwise dropped (logged). Mechanical rejects (no tags, meta text, property names, too long) count as
failed attempts.
Side-effect sample: for 10% of kept slots (hash), Qwen also labels the 30-k non-K semantics on the rewrite, to measure
how often a rewrite adds or removes semantics outside K (training labels for non-K = the original's natural labels).
Task t of T: slots with slot % T == t, sources with hash(mid) % T == t. Chunks of 500 slots, resumable per chunk.
Output: step4/planted/<set>/task{t}_c{j:03d}.jsonl, one row per attempt.
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import s4_common as S

SETS = [("train", dict(split="train", n=40000, ks=(3, 5, 7, 9), max_use=3)),
        ("calib_marked", dict(split="calib", n=5000, ks=(5,), max_use=1)),
        ("eval_k9", dict(split="test_marked_src", n=5000, ks=(9,), max_use=1)),
        ("eval_k7", dict(split="test_marked_src", n=5000, ks=(7,), max_use=1)),
        ("eval_k5", dict(split="test_marked_src", n=5000, ks=(5,), max_use=1))]
SETD = dict(SETS)
EXTRA = 1.04
CHUNK = 500
SIDE_FRAC = 0.10


def slot_key(set_name, slot, ks):
    k = ks[slot % len(ks)]
    rng = random.Random(f"key|{set_name}|{slot}")
    return k, sorted(rng.sample(range(30), k))


def n_slots(set_name, scale=1.0):
    return int(math.ceil(SETD[set_name]["n"] * scale * EXTRA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--ntasks", type=int, default=8)
    ap.add_argument("--sets", default=",".join(s for s, _ in SETS))
    ap.add_argument("--scale", type=float, default=1.0, help="test run: fraction of the target counts")
    ap.add_argument("--nat_root", default=os.path.join(S.S4, "natlabels"))
    ap.add_argument("--out", default=os.path.join(S.S4, "planted"))
    ap.add_argument("--chunk", type=int, default=CHUNK)
    a = ap.parse_args()
    U = S.universe(); names = [u["name"] for u in U]
    runner = None
    tp = os.path.join(C.HOME, "logs", "throughput", "step4"); os.makedirs(tp, exist_ok=True)
    stats = dict(task=a.task, plant=[], verify=[], side=[])
    used = {}                     # (split, mid) -> uses, rebuilt from finished chunk files
    for set_name in a.sets.split(","):
        cfg = SETD[set_name]; sp = cfg["split"]
        nat = S.load_natlabels(sp, a.nat_root)
        msgs = {m["id"]: m for m in C.read_jsonl(os.path.join(S.SPLITS, f"{sp}.jsonl")) if m["id"] in nat}
        pool = sorted(mid for mid in msgs if S.hmod(a.ntasks, "src", mid) == a.task)
        slots = [s for s in range(n_slots(set_name, a.scale)) if s % a.ntasks == a.task]
        od = os.path.join(a.out, set_name); os.makedirs(od, exist_ok=True)
        # usage from every finished chunk of this split (any set), so eval sets never share a source
        for sn, c2 in SETS:
            if c2["split"] != sp: continue
            d2 = os.path.join(a.out, sn)
            if not os.path.isdir(d2): continue
            for f in os.listdir(d2):
                if f.startswith(f"task{a.task}_") and f.endswith(".jsonl"):
                    seen = set()
                    for r in C.read_jsonl(os.path.join(d2, f)):
                        if (r["slot"], r["src_mid"]) not in seen:
                            seen.add((r["slot"], r["src_mid"])); used[(sp, r["src_mid"])] = used.get((sp, r["src_mid"]), 0) + 1
        print(f"[plant] task {a.task} {set_name}: {len(slots)} slots, pool {len(pool)} msgs from {sp} "
              f"({len(nat)} labelled), used so far {sum(1 for (s, _), v in used.items() if s == sp)}", flush=True)
        for j in range(0, len(slots), a.chunk):
            path = os.path.join(od, f"task{a.task}_c{j // a.chunk:03d}.jsonl")
            if os.path.exists(path): continue
            if runner is None:
                runner = S.Runner(C.QWEN, max_model_len=6144)
            chunk = slots[j:j + a.chunk]
            st = {s: dict(slot=s) for s in chunk}
            for s in chunk:
                st[s]["k"], st[s]["K"] = slot_key(set_name, s, cfg["ks"])
                st[s]["done"] = False; st[s]["src"] = None; st[s]["missing"] = None
            rows = []

            def pick(s, attempt):
                K = st[s]["K"]; rng = random.Random(f"src|{set_name}|{s}|{attempt}")
                free = [m for m in pool if used.get((sp, m), 0) < cfg["max_use"]]
                if not free:      # pool exhausted: allow the least-used (logged via reuse field)
                    mu = min(used.get((sp, m), 0) for m in pool); free = [m for m in pool if used.get((sp, m), 0) == mu]
                cand = rng.sample(free, min(300, len(free)))
                best, bestn = None, 99
                for m in cand:
                    npos = sum(nat[m][i] for i in K)
                    if npos < bestn: best, bestn = m, npos
                    if npos == 0: break
                used[(sp, best)] = used.get((sp, best), 0) + 1
                return best

            for attempt in (1, 2, 3, 4):
                act = [s for s in chunk if not st[s]["done"]]
                if not act: break
                for s in act:
                    if attempt in (1, 3): st[s]["src"] = pick(s, attempt); st[s]["missing"] = None
                prompts = []
                for s in act:
                    Kc = [U[i] for i in st[s]["K"]]
                    miss = [U[i]["name"] for i in st[s]["missing"]] if (attempt in (2, 4) and st[s]["missing"]) else None
                    prompts.append(S.plant_prompt(Kc, msgs[st[s]["src"]]["text"], miss))
                replies, pst = runner.generate_kw(prompts, max_tokens=1500, temperature=0.7, top_p=0.9)
                pst.update(set=set_name, chunk=j // a.chunk, attempt=attempt); stats["plant"].append(pst)
                parsed = {}
                for s, r in zip(act, replies):
                    t, why = S.parse_plant(r, msgs[st[s]["src"]]["text"], names)
                    parsed[s] = (t, why, r)
                vpairs, vidx = [], []
                for s in act:
                    t = parsed[s][0]
                    if t is None: continue
                    for i in st[s]["K"]:
                        vpairs.append((U[i], t)); vidx.append((s, i))
                labs, vst = S.label_many(runner, vpairs)
                vst.update(set=set_name, attempt=attempt); stats["verify"].append(vst)
                ver = {}
                for (s, i), d in zip(vidx, labs):
                    m = st[s]["src"]
                    ver.setdefault(s, {})[i] = dict(label=d["label"], raw=d["raw_answer"], quote=d["quote"], reply=d["reply"],
                                                    confirmed=bool(S.confirm(d, msgs[m]["text"], nat[m][i])))
                for s in act:
                    t, why, r = parsed[s]; m = st[s]["src"]
                    v = ver.get(s, {})
                    conf = t is not None and all(v[i]["confirmed"] for i in st[s]["K"])
                    miss = [i for i in st[s]["K"] if not v.get(i, {}).get("confirmed")]
                    st[s]["missing"] = miss if t is not None else st[s]["K"]
                    rows.append(dict(set=set_name, slot=s, k=st[s]["k"], K=[U[i]["cid"] for i in st[s]["K"]], attempt=attempt,
                                     src_mid=m, src_source=msgs[m]["source"], src_uses=used.get((sp, m), 0),
                                     already_present=[U[i]["cid"] for i in st[s]["K"] if nat[m][i]],
                                     original=msgs[m]["text"], rewrite=t, parse=why, reply=r,
                                     verify={U[i]["cid"]: v[i] for i in v}, missing=[U[i]["cid"] for i in miss],
                                     confirmed=bool(conf)))
                    if conf: st[s]["done"] = True
                print(f"[plant] {set_name} chunk {j // a.chunk} attempt {attempt}: {len(act)} tried, "
                      f"{sum(1 for s in act if st[s]['done'])} confirmed, parse fails "
                      f"{sum(1 for s in act if parsed[s][0] is None)}", flush=True)
            # side-effect sample on kept rewrites
            kept = [r for r in rows if r["confirmed"] and S.h01("side", set_name, r["slot"]) < SIDE_FRAC]
            spairs, sidx = [], []
            for ri, r in enumerate(kept):
                Kset = set(r["K"])
                for i, u in enumerate(U):
                    if u["cid"] not in Kset: spairs.append((u, r["rewrite"])); sidx.append((ri, i))
            labs, sst = S.label_many(runner, spairs); stats["side"].append(sst)
            for (ri, i), d in zip(sidx, labs):
                kept[ri].setdefault("side", {})[U[i]["cid"]] = dict(label=d["label"], quote=d["quote"], reply=d["reply"])
            C.atomic_write_jsonl(path, rows)
            json.dump(stats, open(os.path.join(tp, f"plant_task{a.task}{'_smoke' if a.scale < 1 else ''}.json"), "w"), indent=1)
            print(f"[plant] wrote {path}: {len(rows)} attempts, {sum(r['confirmed'] for r in rows)}/{len(chunk)} slots kept", flush=True)


if __name__ == "__main__":
    main()
