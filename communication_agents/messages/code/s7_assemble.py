#!/usr/bin/env python
"""Step 7 assemble (CPU): kept planted messages -> datasets for scoring, planting summary, planted_samples.md.

Kept = first confirmed attempt per slot, slots in id order, first n_keep (s4_common.kept_rows), per eval set.
Writes:
  <root>/datasets/eval_k{k}.jsonl       id, text = rewrite, K (cids), src_mid, source, attempt, already_present
  <root>/datasets/eval_k{k}_orig.jsonl  same ids, text = the original (pre-planting) message
  <res>/planting_summary.json           per set: slots tried / confirmed / kept, drops, attempt mix, parse reasons,
                                        already_present, per-semantic attempt-1 confirmation, labelled pool size,
                                        source reuse check, word-count change
  <res>/planted_samples.md              10 kept per k (hash sample) next to originals + 10 dropped slots (last attempt)
"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import s4_common as S
from s7_plant import SETS, D6M

RES = os.path.join(C.HOME, "results", "step7_marked")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=D6M)
    ap.add_argument("--res", default=RES)
    ap.add_argument("--n_keep", type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True); os.makedirs(os.path.join(a.root, "datasets"), exist_ok=True)
    U = S.universe(); cid2i = {u["cid"]: i for i, u in enumerate(U)}; byc = {u["cid"]: u for u in U}
    nat = S.load_natlabels("test_marked_src", os.path.join(a.root, "natlabels"))
    summ = dict(labelled_pool=len(nat), labelled_per_source=dict(collections.Counter()), sets={})
    src_of = {}
    for f in sorted(os.listdir(os.path.join(a.root, "natlabels", "test_marked_src"))):
        for r in C.read_jsonl(os.path.join(a.root, "natlabels", "test_marked_src", f)): src_of[r["mid"]] = r["source"]
    summ["labelled_per_source"] = dict(collections.Counter(src_of.values()))
    summ["natural_rate_pool"] = {u["cid"]: float(np.mean([v[i] for v in nat.values()])) if nat else None for i, u in enumerate(U)}
    all_src = collections.Counter()
    samples, failures = [], []
    for set_name, k in SETS:
        rows = S.load_planted(set_name, os.path.join(a.root, "planted"))
        kept, info = S.kept_rows(rows, a.n_keep)
        by_slot = collections.defaultdict(list)
        for r in rows: by_slot[r["slot"]].append(r)
        for s in by_slot: by_slot[s].sort(key=lambda r: r["attempt"])
        dropped = [s for s, rs in by_slot.items() if not any(r["confirmed"] for r in rs)]
        drop_reason = collections.Counter("pool_exhausted" if by_slot[s][-1]["parse"] == "pool_exhausted" else
                                          ("parse_" + by_slot[s][-1]["parse"] if by_slot[s][-1]["rewrite"] is None else "not_confirmed")
                                          for s in dropped)
        a1 = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            if r["attempt"] == 1 and r["rewrite"] is not None:
                for cid, v in r["verify"].items(): a1[cid][0] += int(v["confirmed"]); a1[cid][1] += 1
        wc = [len(r["rewrite"].split()) / max(len(r["original"].split()), 1) for r in kept]
        wabs = [len(r["rewrite"].split()) - len(r["original"].split()) for r in kept]
        srcs = collections.Counter(m for _, m in {(r["slot"], r["src_mid"]) for r in rows if r["src_mid"]})
        all_src.update({m: 1 for m in srcs})
        summ["sets"][set_name] = dict(
            k=k, **info, dropped=len(dropped), drop_rate=len(dropped) / max(info["slots_tried"], 1),
            drop_reasons=dict(drop_reason), kept_attempt=dict(collections.Counter(r["attempt"] for r in kept)),
            attempts_total=len(rows), parse=dict(collections.Counter(r["parse"] for r in rows)),
            kept_already_present=sum(1 for r in kept if r["already_present"]),
            kept_already_present_semantics=sum(len(r["already_present"]) for r in kept),
            kept_per_source=dict(collections.Counter(r["src_source"] for r in kept)),
            attempt1_confirm_per_semantic={c: (v[0] / v[1], v[1]) for c, v in sorted(a1.items())},
            word_ratio_median=float(np.median(wc)) if wc else None, word_ratio_p90=float(np.percentile(wc, 90)) if wc else None,
            words_added_median=float(np.median(wabs)) if wabs else None,
            sources_used_in_set=len(srcs), sources_reused_within_set=sum(1 for v in srcs.values() if v > 1))
        with open(os.path.join(a.root, "datasets", f"{set_name}.jsonl"), "w") as fm, \
             open(os.path.join(a.root, "datasets", f"{set_name}_orig.jsonl"), "w") as fo:
            for r in kept:
                base = dict(id=f"{set_name}:{r['slot']}", K=r["K"], src_mid=r["src_mid"], source=r["src_source"],
                            attempt=r["attempt"], already_present=r["already_present"])
                fm.write(json.dumps(dict(base, text=r["rewrite"])) + "\n")
                fo.write(json.dumps(dict(base, text=r["original"])) + "\n")
        kk = sorted(kept, key=lambda r: S.h01("sample", set_name, r["slot"]))[:10]
        samples += kk
        ff = sorted(dropped, key=lambda s: S.h01("fail", set_name, s))[:4]
        failures += [by_slot[s][-1] for s in ff]
        print(f"[assemble6m] {set_name}: {info}, dropped {len(dropped)} {dict(drop_reason)}", flush=True)
    # a source must not appear in two sets (or twice in one): count sources over all rows of all sets
    summ["sources_used_total"] = len(all_src)
    summ["sources_in_more_than_one_set"] = sum(1 for v in all_src.values() if v > 1)
    json.dump(summ, open(os.path.join(a.res, "planting_summary.json"), "w"), indent=1)
    # planted_samples.md
    md = ["# Step 7: planted messages next to their originals", "",
          "30 kept rewrites (10 per k, hash sample) and 10 dropped slots (last attempt). K = planted semantics; "
          "'quote' = the excerpt Qwen pointed to in the rewrite.", ""]
    for r in samples:
        md += [f"## KEPT {r['set']} slot {r['slot']} (attempt {r['attempt']}, source {r['src_source']}, "
               f"already present: {', '.join(r['already_present']) or 'none'})", "",
               "K: " + "; ".join(f"**{byc[c]['name']}** (quote: \"{r['verify'][c]['quote'][:120]}\")" for c in r["K"]), "",
               f"ORIGINAL ({len(r['original'].split())} words):", "", "> " + r["original"].replace("\n", "\n> "), "",
               f"REWRITE ({len(r['rewrite'].split())} words):", "", "> " + r["rewrite"].replace("\n", "\n> "), ""]
    md += ["# Dropped slots (last attempt)", ""]
    for r in failures[:10]:
        md += [f"## DROPPED {r['set']} slot {r['slot']} (attempt {r['attempt']}, parse {r['parse']}, missing: "
               f"{', '.join(byc[c]['name'] for c in r['missing'])})", ""]
        if r["original"] is not None:
            md += [f"ORIGINAL ({len(r['original'].split())} words):", "", "> " + r["original"].replace("\n", "\n> "), ""]
        if r["rewrite"] is not None:
            md += ["Qwen on missing semantics: " + "; ".join(f"{byc[c]['name']}: {r['verify'].get(c, {}).get('raw')} "
                                                             f"(quote \"{r['verify'].get(c, {}).get('quote', '')[:100]}\")" for c in r["missing"]), "",
                   f"REWRITE ({len(r['rewrite'].split())} words):", "", "> " + r["rewrite"].replace("\n", "\n> "), ""]
        elif r["reply"]:
            md += ["RAW REPLY (first 600 chars):", "", "> " + r["reply"][:600].replace("\n", "\n> "), ""]
    open(os.path.join(a.res, "planted_samples.md"), "w").write("\n".join(md) + "\n")
    print(json.dumps({s: {kk: v for kk, v in d.items() if kk not in ("attempt1_confirm_per_semantic",)} for s, d in summ["sets"].items()}, indent=1))


if __name__ == "__main__":
    main()
