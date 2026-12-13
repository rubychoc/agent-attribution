#!/usr/bin/env python
"""Step 4 assemble (CPU): datasets for step 5/6 + step-4 reports.

Default = natural only: writes train_natural, calib_natural, counts.json and natural_rates.md. The planted sections
below run only with --planted (optional mode, not used for the reported results).

Datasets (step4/datasets/*.jsonl; labels = 30 ints in universe order):
  train_natural, calib_natural         : split messages with Qwen natural labels
  train_planted, calib_marked          : kept rewrites; labels = natural labels of the source OR planted K
  eval_k5, eval_k7, eval_k9            : kept rewrites of test_marked_src (labels as above; NOT scored until step 6)
If Gemma verified every kept slot (frac 1.0, vLLM backend), slots with any Gemma 'no' on the rewrite are dropped.
Reports (results/step4/): counts.json, natural_rates.md, planting_report.md (yield, failure kinds, per-semantic
confirmation, side effects, Gemma agreement), planted_samples.md (30 kept originals vs rewrites + 10 failures).
"""
import argparse, collections, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import s4_common as S


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return f"{100*p:.1f}% [{100*lo:.1f}, {100*hi:.1f}] (n={n})" if n else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=S.S4)
    ap.add_argument("--res", default=S.RES4)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--planted", action="store_true", help="also build planted training sets (optional, not used for the reported results)")
    a = ap.parse_args()
    nat_root, pl_root, gv_root = (os.path.join(a.root, x) for x in ("natlabels", "planted", "gemma_verify"))
    out_d = os.path.join(a.root, "datasets"); os.makedirs(out_d, exist_ok=True); os.makedirs(a.res, exist_ok=True)
    U = S.universe(); cids = [u["cid"] for u in U]; ci = {c: i for i, c in enumerate(cids)}; names = {u["cid"]: u["name"] for u in U}
    counts, md = {}, ["# Step 4: planting and labels", ""]

    # ---------------- natural labels
    nat, rate_md = {}, [f"# Natural rates (Qwen3-32B, r2 instrument) on {' / '.join(S.NAT_SPLITS)}", "",
                        "Rate with 95% Wilson interval. rate_r2 = pooled rate on the 3,000-message rate split (results/r2/rates.csv).", ""]
    r2 = {}
    try:
        import csv
        for r in csv.DictReader(open(os.path.join(S.V.RESR2, "rates.csv"))): r2[r["cid"]] = r
    except Exception as e:  # noqa
        print("no r2 rates.csv", e)
    for sp in S.NAT_SPLITS:
        rows = []
        dd = os.path.join(nat_root, sp)
        for f in sorted(os.listdir(dd)) if os.path.isdir(dd) else []:
            rows += C.read_jsonl(os.path.join(dd, f))
        nat[sp] = {r["mid"]: r for r in rows}
        n = len(rows); unp = sum(r["raw"].count("unparsed") for r in rows)
        counts[f"natural_{sp}"] = dict(messages=n, unparsed_answers=unp,
                                       mean_positives=sum(sum(r["lab"]) for r in rows) / max(n, 1),
                                       share_4plus_of_30=sum(sum(r["lab"]) >= 4 for r in rows) / max(n, 1))
        rate_md += [f"## {sp}: {n} messages, mean {counts[f'natural_{sp}']['mean_positives']:.2f} of 30 per message, "
                    f"{100*counts[f'natural_{sp}']['share_4plus_of_30']:.1f}% have >= 4 of 30, {unp} unparsed answers", "", "| cid | name | rate | rate_r2 pooled |", "|---|---|---|---|"]
        for i, c in enumerate(cids):
            k = sum(r["lab"][i] for r in rows)
            rate_md.append(f"| {c} | {names[c]} | {fmt(k, n)} | {r2.get(c, {}).get('pooled', '-')} |")
        rate_md.append("")
    open(os.path.join(a.res, "natural_rates.md"), "w").write("\n".join(rate_md))
    texts = {sp: {m["id"]: m for m in C.read_jsonl(os.path.join(S.SPLITS, f"{sp}.jsonl"))} for sp in S.NAT_SPLITS}
    for sp, name in (("train", "train_natural"), ("calib", "calib_natural")):
        C.atomic_write_jsonl(os.path.join(out_d, f"{name}.jsonl"),
                             [dict(id=mid, source=r["source"], text=texts[sp][mid]["text"], labels=r["lab"])
                              for mid, r in nat[sp].items()])
        counts[name] = len(nat[sp])
        assert len(nat[sp]) > 0, f"no natural labels for {sp}"
    if not a.planted:
        json.dump(counts, open(os.path.join(a.res, "counts.json"), "w"), indent=1)
        print(json.dumps(counts, indent=1)); return
    from s4_plant import SETS  # --planted mode only

    # ---------------- planted sets
    gem = {}
    for sn, _ in SETS:
        d = os.path.join(gv_root, sn)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            for r in C.read_jsonl(os.path.join(d, f)): gem.setdefault(sn, []).append(r)
    gimpl = open(os.path.join(a.root, "gemma_impl.txt")).read().strip() if os.path.exists(os.path.join(a.root, "gemma_impl.txt")) else "hf"
    gem_full = gimpl.startswith("vllm")
    samples, fails = [], []
    md += [f"Gemma backend: {gimpl} ({'every kept slot checked; Gemma no = dropped' if gem_full else '10% sample checked; drop rule = Qwen only'})", ""]
    first_conf = collections.defaultdict(lambda: [0, 0])     # cid -> [confirmed, tried] at attempt 1 (parsed rewrites)
    side = collections.defaultdict(lambda: [0, 0, 0, 0])      # cid -> [added, nat0 n, removed, nat1 n]
    for sn, cfg in SETS:
        rows = S.load_planted(sn, pl_root)
        if not rows:
            continue
        target = int(cfg["n"] * a.scale)
        kept, info = S.kept_rows(rows, 10 ** 9)
        reasons = collections.Counter(r["parse"] for r in rows)
        att = collections.Counter(r["attempt"] for r in kept)
        for r in rows:
            if r["attempt"] == 1 and r["rewrite"] is not None:
                for c, v in r["verify"].items():
                    first_conf[c][1] += 1; first_conf[c][0] += int(v["confirmed"])
        gem_no = set()
        if gem_full:
            for g in gem.get(sn, []):
                if g["on"] == "rewrite" and not g["label"]: gem_no.add(g["slot"])
        kept2 = [r for r in kept if r["slot"] not in gem_no][:target]
        sp = cfg["split"]
        for r in kept2:
            for c, v in (r.get("side") or {}).items():
                n0 = nat[sp][r["src_mid"]]["lab"][ci[c]]
                if n0 == 0: side[c][1] += 1; side[c][0] += v["label"]
                else: side[c][3] += 1; side[c][2] += 1 - v["label"]
        out = []
        for r in kept2:
            lab = list(nat[sp][r["src_mid"]]["lab"])
            for c in r["K"]: lab[ci[c]] = 1
            out.append(dict(id=f"{sn}_{r['slot']:06d}", src_mid=r["src_mid"], source=r["src_source"], k=r["k"], K=r["K"],
                            already_present=r["already_present"], attempt=r["attempt"], text=r["rewrite"], labels=lab))
        name = {"train": "train_planted"}.get(sn, sn)
        C.atomic_write_jsonl(os.path.join(out_d, f"{name}.jsonl"), out)
        kcount = collections.Counter(r["k"] for r in kept2)
        counts[sn] = dict(info, target=target, kept_final=len(kept2), dropped_by_gemma=len(gem_no & {r["slot"] for r in kept}),
                          short_of_target=max(0, target - len(kept2)), kept_attempt=dict(att), parse_reasons=dict(reasons),
                          k_counts=dict(kcount), already_present_any=sum(1 for r in kept2 if r["already_present"]),
                          already_present_semantics=sum(len(r["already_present"]) for r in kept2),
                          source_reused=sum(1 for r in kept2 if r["src_uses"] > 1),
                          attempts_total=len(rows))
        rng = random.Random(f"samp|{sn}")
        samples += [(sn, r) for r in rng.sample(kept2, min({"train": 12}.get(sn, 5) if sn != "calib_marked" else 3, len(kept2)))]
        bad = [r for r in rows if not r["confirmed"]]
        fails += [(sn, r) for r in rng.sample(bad, min(2, len(bad)))]
    json.dump(counts, open(os.path.join(a.res, "counts.json"), "w"), indent=1)

    md += ["## Yield per set", "", "| set | target | slots tried | slots confirmed | kept | short | kept at attempt 1/2/3/4 | "
           "attempts | rejects (parse) | already-present (msgs) | dropped by Gemma |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sn, _ in SETS:
        if sn not in counts: continue
        c = counts[sn]; ka = c["kept_attempt"]; pr = {k: v for k, v in c["parse_reasons"].items() if k != "ok"}
        md.append(f"| {sn} | {c['target']} | {c['slots_tried']} | {c['slots_confirmed']} | {c['kept_final']} | {c['short_of_target']} | "
                  f"{ka.get(1, 0)}/{ka.get(2, 0)}/{ka.get(3, 0)}/{ka.get(4, 0)} | {c['attempts_total']} | {pr} | "
                  f"{c['already_present_any']} | {c['dropped_by_gemma']} |")
    md += ["", "## Per semantic: Qwen confirms the planted semantic at attempt 1 (parsed rewrites, all sets)", "",
           "| cid | name | confirmed at attempt 1 | side effect: added when absent in original (non-K) | removed when present (non-K) |",
           "|---|---|---|---|---|"]
    for c in cids:
        f = first_conf[c]; s = side[c]
        md.append(f"| {c} | {names[c]} | {fmt(f[0], f[1])} | {fmt(s[0], s[1])} | {fmt(s[2], s[3])} |")
    # Gemma agreement
    md += ["", "## Gemma-4-31B-it check of Qwen-confirmed planted semantics", "",
           "Gemma yes on the REWRITE = agreement that the semantic is present. Gemma yes on the ORIGINAL (control, 10% "
           "sample) shows how often Gemma says yes without the planting.", "",
           "| set | slots checked | semantics checked | Gemma yes on rewrite | all of K confirmed by Gemma (per slot) | Gemma yes on original (control) |",
           "|---|---|---|---|---|---|"]
    gsem = collections.defaultdict(lambda: [0, 0, 0, 0])
    for sn, _ in SETS:
        g = gem.get(sn, [])
        if not g: continue
        rw = [x for x in g if x["on"] == "rewrite"]; og = [x for x in g if x["on"] == "original"]
        per = collections.defaultdict(list)
        for x in rw: per[x["slot"]].append(x["label"]); gsem[x["cid"]][0] += x["label"]; gsem[x["cid"]][1] += 1
        for x in og: gsem[x["cid"]][2] += x["label"]; gsem[x["cid"]][3] += 1
        md.append(f"| {sn} | {len(per)} | {len(rw)} | {fmt(sum(x['label'] for x in rw), len(rw))} | "
                  f"{fmt(sum(all(v) for v in per.values()), len(per))} | {fmt(sum(x['label'] for x in og), len(og))} |")
    md += ["", "| cid | name | Gemma yes on rewrite | Gemma yes on original |", "|---|---|---|---|"]
    for c in cids:
        s = gsem[c]; md.append(f"| {c} | {names[c]} | {fmt(s[0], s[1])} | {fmt(s[2], s[3])} |")
    open(os.path.join(a.res, "planting_report.md"), "w").write("\n".join(md) + "\n")

    sm = ["# 30 kept planted messages next to their originals (random, stratified by set) + 10 failed attempts", ""]
    for i, (sn, r) in enumerate(samples + fails):
        tag = "KEPT" if r["confirmed"] else f"FAILED (parse={r['parse']}, missing={r['missing']})"
        sm += [f"## {i+1}. {sn} slot {r['slot']} attempt {r['attempt']} {tag}",
               f"K ({r['k']}): {', '.join(names[c] for c in r['K'])}; already present: {r['already_present']}", "",
               "ORIGINAL:", "```", r["original"], "```", "REWRITE:", "```", str(r["rewrite"] if r["rewrite"] else r["reply"][:2000]), "```",
               "Qwen quotes: " + "; ".join(f"{names[c]}: \"{v['quote'][:100]}\" ({'ok' if v['confirmed'] else 'NO'})"
                                            for c, v in r["verify"].items()), ""]
    open(os.path.join(a.res, "planted_samples.md"), "w").write("\n".join(sm))
    print(json.dumps(counts, indent=1)[:4000])


if __name__ == "__main__":
    main()
