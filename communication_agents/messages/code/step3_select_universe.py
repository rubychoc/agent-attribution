#!/usr/bin/env python
"""r2 step 2 report (CPU). Writes only to H/results/r2/.

Per candidate: rate per source (ShareGPT, WildChat, LMSYS) and pooled with 95% Wilson CI; raw yes rate; quote
failures; Gemma rate; Cohen's kappa (bootstrap 95% CI) on all Gemma pairs and on the LMSYS pairs only (LMSYS
messages were never shown to the tightening step, so that kappa is a clean check); the r1 rate/kappa of the
original definition for tightened candidates.
Also: labels_qwen.npz (label matrix for tradeoff.py), phi.npy + phi_ids.json, rates.csv, rates.md
(table + 5 yes / 5 no / up to 3 Qwen-Gemma disagreements per candidate), greedy30.json and tradeoff_greedy30.md
(the greedy selection rule on the r2 data; informative only, no selection is made here).
"""
import csv, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import sources as V
sys.path.insert(0, V.RESR2)
import tradeoff as T
from step2_report import wilson, kappa, kappa_ci


def main(cands_path=None, msgs_path=None, s2=None, res=None):
    res = res or V.RESR2; s2 = s2 or V.S2R2
    os.makedirs(res, exist_ok=True)
    cands = json.load(open(cands_path or os.path.join(V.S1R2, "candidates_r2.json")))["candidates"]
    msgs = C.read_jsonl(msgs_path or os.path.join(V.SPLITS_R2, "rate.jsonl"))
    mid_ix = {m["id"]: i for i, m in enumerate(msgs)}; text = {m["id"]: m["text"] for m in msgs}
    srcs = [s for s in V.SOURCES if any(m["source"] == s for m in msgs)]
    Y = np.full((len(cands), len(msgs)), -1, dtype=np.int8)
    rows, ex, missing = [], [], []
    rng = random.Random(0)
    for ci, c in enumerate(cands):
        qp = os.path.join(s2, "qwen", f"{c['cid']}.jsonl")
        if not os.path.exists(qp): missing.append(c["cid"]); continue
        q = C.read_jsonl(qp)
        for r in q: Y[ci, mid_ix[r["mid"]]] = r["label"]
        row = dict(cid=c["cid"], name=c["name"], origin=c["origin"], r1_cid=c.get("r1_cid", ""), n=len(q))
        for s in srcs + ["all"]:
            sub = [r for r in q if s == "all" or r["source"] == s]
            k = sum(r["label"] for r in sub); p, lo, hi = wilson(k, len(sub))
            row.update({f"rate_{s}": round(p, 4), f"lo_{s}": round(lo, 4), f"hi_{s}": round(hi, 4)})
        ny = sum(r["raw_answer"] == "yes" for r in q)
        row["raw_yes_rate"] = round(ny / len(q), 4)
        row["quote_fail_among_yes"] = round(sum(r["raw_answer"] == "yes" and not r["quote_ok"] for r in q) / max(1, ny), 4)
        gp = os.path.join(s2, "gemma", f"{c['cid']}.jsonl")
        qa = {r["mid"]: r for r in q}
        dis = []
        if os.path.exists(gp):
            g = {r["mid"]: r for r in C.read_jsonl(gp)}
            ids = [m for m in g if m in qa]
            a_, b_ = [qa[m]["label"] for m in ids], [g[m]["label"] for m in ids]
            row.update(n_gemma=len(ids), gemma_rate=round(float(np.mean(b_)), 4) if b_ else float("nan"),
                       kappa=round(kappa(a_, b_), 4))
            lo, hi = kappa_ci(a_, b_); row.update(kappa_lo=round(lo, 4), kappa_hi=round(hi, 4))
            idl = [m for m in ids if qa[m]["source"] == "lmsys"]
            al, bl = [qa[m]["label"] for m in idl], [g[m]["label"] for m in idl]
            row.update(n_gemma_lmsys=len(idl), kappa_lmsys=round(kappa(al, bl), 4))
            lo, hi = kappa_ci(al, bl); row.update(kappa_lmsys_lo=round(lo, 4), kappa_lmsys_hi=round(hi, 4))
            dis = [(m, qa[m], g[m]) for m in ids if qa[m]["label"] != g[m]["label"]]
        else:
            row.update(n_gemma=0, gemma_rate=float("nan"), kappa=float("nan"), kappa_lo=float("nan"),
                       kappa_hi=float("nan"), n_gemma_lmsys=0, kappa_lmsys=float("nan"),
                       kappa_lmsys_lo=float("nan"), kappa_lmsys_hi=float("nan"))
        row["r1_rate_all"] = c.get("r1_rate_all", ""); row["r1_kappa"] = c.get("r1_kappa", "")
        row["tighten_mode"] = c.get("tighten_mode", "")
        rows.append(row)
        yes = [r for r in q if r["label"] == 1]; no = [r for r in q if r["label"] == 0]
        ex.append((c, row, rng.sample(yes, min(5, len(yes))), rng.sample(no, min(5, len(no))),
                   rng.sample(dis, min(3, len(dis)))))
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(os.path.join(res, "rates.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    cids = [c["cid"] for c in cands]
    np.savez(os.path.join(res, "labels_qwen.npz"), Y=Y, cids=np.array(cids), sources=np.array([m["source"] for m in msgs]),
             mids=np.array([m["id"] for m in msgs]))
    present = [i for i in range(len(cands)) if (Y[i] >= 0).all()]
    Yp = Y[present].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.corrcoef(Yp) if len(present) > 1 else np.zeros((len(present),) * 2)
    np.save(os.path.join(res, "phi.npy"), np.nan_to_num(phi))
    json.dump(dict(ids=[cids[i] for i in present], n_messages=len(msgs)), open(os.path.join(res, "phi_ids.json"), "w"))

    # greedy pick (informative) + tradeoff
    sel, info = T.greedy_pick([{k: str(v) for k, v in r.items()} for r in rows], Y, cids, srcs=srcs)
    tr_md = ""
    if len(sel) >= 5:
        trows, head, tsrcs = T.run(sel, Y, cids, [m["source"] for m in msgs], [5, 7, 9, 11], 300)
        tr_md = head + "\n" + T.format_table(trows, tsrcs)
        json.dump(dict(cids=sel, names=[cands[cids.index(c)]["name"] for c in sel], info=info, header=head,
                       rows=trows), open(os.path.join(res, "greedy30.json"), "w"), indent=1)
    with open(os.path.join(res, "tradeoff_greedy30.md"), "w") as fh:
        fh.write("# Greedy pick on r2 data (informative only; not a selection)\n\nRule: "
                 "rate 4-30% in every source (ShareGPT, WildChat, LMSYS), kappa >= 0.3, most common first, skip if phi "
                 f"> 0.35 with any picked one, first 30. Eligible: {info['eligible']}; picked {len(sel)}.\n\n")
        for c in sel:
            r = next(x for x in rows if x["cid"] == c)
            fh.write(f"- {c} {r['name']}: pooled {100*r['rate_all']:.1f}%, kappa {r['kappa']:.2f}\n")
        fh.write("\n" + tr_md + "\n")

    def short(t, k=350):
        t = t.replace("\n", " ")
        return t if len(t) <= k else t[:k] + " ..."
    def bands(lo, hi, kmin):
        return sum(1 for r in rows if all(lo <= r[f"rate_{s}"] <= hi for s in srcs) and r["kappa"] >= kmin)
    with open(os.path.join(res, "rates.md"), "w") as fh:
        fh.write("# r2: natural rates of the tightened r1 candidates and the round-2 common-semantics candidates\n\n")
        sc = ", ".join(f"{s}: {sum(m['source'] == s for m in msgs)}" for s in srcs)
        fh.write(f"Rate split r2: {len(msgs)} messages ({sc}). Labeller Qwen3-32B on every pair, one yes/no question "
                 "per candidate x message, TIGHT definition; a yes whose quote is not in the message counts as no (r2 "
                 "quote check treats all quote marks as one). Gemma-4-31B-it (hf backend) on a deterministic ~20%. "
                 "95% Wilson intervals; kappa intervals by bootstrap. kappa LMSYS = agreement on LMSYS messages only, "
                 "which the tightening step never saw.\n\n")
        if missing: fh.write(f"Missing Qwen labels for {len(missing)} candidates: {', '.join(missing)}\n\n")
        fh.write("Counts (descriptive): candidates with rate in band in EVERY source and kappa >= threshold\n\n"
                 "| band | kappa >= 0.3 | >= 0.5 | >= 0.6 |\n|---|---|---|---|\n")
        for lo, hi in ((0.04, 0.30), (0.10, 0.30), (0.15, 0.30), (0.15, 0.35)):
            fh.write(f"| {100*lo:.0f}-{100*hi:.0f}% | {bands(lo, hi, .3)} | {bands(lo, hi, .5)} | {bands(lo, hi, .6)} |\n")
        fh.write("\n| cid | name | origin | " + " | ".join(f"{s} [95% CI]" for s in srcs) +
                 " | pooled | raw yes | quote fail | Gemma rate | kappa [95% CI] (n) | kappa LMSYS (n) | r1 rate / kappa |\n")
        fh.write("|" + "---|" * (11 + len(srcs)) + "\n")
        for r in sorted(rows, key=lambda r: -r["rate_all"]):
            r1 = (f"{100*float(r['r1_rate_all']):.1f}% / {float(r['r1_kappa']):.2f}"
                  if r["origin"] == "r1" and r["r1_rate_all"] not in ("", None) and r["r1_kappa"] not in ("", None) else "-")
            fh.write(f"| {r['cid']} | {r['name']} | {r['origin']} | " + " | ".join(
                f"{100*r[f'rate_{s}']:.1f}% [{100*r[f'lo_{s}']:.1f}, {100*r[f'hi_{s}']:.1f}]" for s in srcs) +
                f" | {100*r['rate_all']:.1f}% | {100*r['raw_yes_rate']:.1f}% | {100*r['quote_fail_among_yes']:.0f}% | "
                f"{100*r['gemma_rate']:.1f}% | {r['kappa']:.2f} [{r['kappa_lo']:.2f}, {r['kappa_hi']:.2f}] ({r['n_gemma']}) | "
                f"{r['kappa_lmsys']:.2f} ({r['n_gemma_lmsys']}) | {r1} |\n")
        fh.write("\n## Examples per candidate\n\n")
        for c, r, yes, no, dis in ex:
            fh.write(f"### {c['cid']} {c['name']} ({c['origin']}, pooled {100*r['rate_all']:.1f}%, kappa {r['kappa']:.2f})\n\n"
                     f"TIGHT: {c['definition']}\n\nORIGINAL: {c['definition_orig']}\n\n**YES**\n\n")
            for e in yes: fh.write(f"- [{e['mid']}] quote: \"{short(e['quote'], 150)}\"\n  > {short(text[e['mid']])}\n")
            fh.write("\n**NO**\n\n")
            for e in no: fh.write(f"- [{e['mid']}] (raw {e['raw_answer']}{', quote not found' if e['raw_answer'] == 'yes' else ''})\n  > {short(text[e['mid']])}\n")
            if dis:
                fh.write("\n**Qwen vs Gemma disagreements**\n\n")
                for m, qr, gr in dis:
                    fh.write(f"- [{m}] Qwen {qr['label']} (\"{short(qr['quote'], 80)}\"), Gemma {gr['label']} "
                             f"(\"{short(gr['quote'], 80)}\")\n  > {short(text[m])}\n")
            fh.write("\n")
    print(f"[r2report] {len(rows)} candidates, {len(missing)} missing; greedy picked {len(sel)} of {info['eligible']}")
    if tr_md: print(tr_md)


if __name__ == "__main__":
    main()
