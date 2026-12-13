#!/usr/bin/env python
"""Step 7 report (CPU): vendor catch rate (TPR) on marked test messages, with the step-5 detector and thresholds.

Inputs: step7_marked/scores/eval_k{k}.npz (rewrites) and eval_k{k}_orig.npz (the same messages before planting),
step7_marked/datasets/eval_k{k}.jsonl (K per message, source), step5/thresholds.json (fit on calib only),
results/step6/test_unmarked_metrics.json (vendor false matches and adversary drop rate on 98,778 unmarked messages).
For each threshold level (30/10/5/1% calib FPR) and k in {5,7,9}, every m:
  - TPR = share of marked messages with >= m of their own K's heads firing (Wilson 95% CI), overall and per source;
  - baseline: the same rule on the originals (before planting), same K;
  - per-semantic recall on the planted semantic (head fires on the rewrite, among messages whose K contains it), and the
    same head on the originals;
  - adversary broad rule on marked: share of marked messages with >= m of the 30 heads firing (the drop rate of marked).
Writes results/step7_marked/marked_report.md, marked_metrics.json.
"""
import argparse, json, os
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
_DATA = os.environ.get("COMM_MSG_DATA", os.path.join(_ROOT, "workdir"))  # intermediate and shipped data

D = _DATA
HOME = _ROOT


def wilson(k, n, z=1.96):
    if n == 0: return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def pct(x, d=1):
    return f"{x[0] * 100:.{d}f}% [{x[1] * 100:.{d}f}, {x[2] * 100:.{d}f}]"


def load(scores, data, k, cid2i):
    rows = [json.loads(l) for l in open(os.path.join(data, f"eval_k{k}.jsonl"))]
    out = {}
    for tag in ("", "_orig"):
        z = np.load(os.path.join(scores, f"eval_k{k}{tag}.npz"), allow_pickle=True)
        ids = [str(i) for i in z["ids"]]
        assert ids == [r["id"] for r in rows], f"id order mismatch eval_k{k}{tag}"
        out[tag or "marked"] = z["probs"].astype(np.float32)
    Kmask = np.zeros((len(rows), 30), dtype=bool)
    for i, r in enumerate(rows):
        for c in r["K"]: Kmask[i, cid2i[c]] = True
    assert (Kmask.sum(1) == k).all()
    src = np.array([r["source"] for r in rows])
    return rows, out["marked"], out["_orig"], Kmask, src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=os.path.join(D, "step7_marked/scores"))
    ap.add_argument("--data", default=os.path.join(D, "step7_marked/datasets"))
    ap.add_argument("--thr", default=os.path.join(D, "step5/thresholds.json"))
    ap.add_argument("--unmarked", default=os.path.join(HOME, "results/step6/test_unmarked_metrics.json"))
    ap.add_argument("--summary", default=os.path.join(HOME, "results/step7_marked/planting_summary.json"))
    ap.add_argument("--gemma", default=os.path.join(HOME, "results/step7_marked/gemma_agreement.json"))
    ap.add_argument("--res", default=os.path.join(HOME, "results/step7_marked"))
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True)
    T = json.load(open(a.thr)); cids = T["cids"]; cid2i = {c: i for i, c in enumerate(cids)}
    UM = json.load(open(a.unmarked))
    SUM = json.load(open(a.summary)) if os.path.exists(a.summary) else None
    names = {}
    try:
        import sys; sys.path.insert(0, os.path.join(HOME, "src")); import s4_common as S
        names = {u["cid"]: u["name"] for u in S.universe()}
        assert [u["cid"] for u in S.universe()] == cids, "threshold cid order != universe order"
    except ImportError:
        pass
    data = {k: load(a.scores, a.data, k, cid2i) for k in (5, 7, 9)}
    M = dict(thresholds_fit_on=T["fit_on"], model=T.get("model"), n={k: len(data[k][0]) for k in data},
             per_source_n={k: {s: int((data[k][4] == s).sum()) for s in sorted(set(data[k][4]))} for k in data}, levels={})
    for lev in [str(x) for x in T["targets"]]:
        thr = np.array(T["thresholds"][lev], dtype=np.float32)
        L = M["levels"][lev] = {}
        for k, (rows, Pm, Po, Km, src) in data.items():
            Fm, Fo = Pm >= thr, Po >= thr
            hm, ho = (Fm & Km).sum(1), (Fo & Km).sum(1)
            cm, co = Fm.sum(1), Fo.sum(1)
            n = len(rows); sources = sorted(set(src))
            E = L[str(k)] = dict(tpr={}, tpr_orig={}, tpr_src={}, tpr_orig_src={}, adv_drop_marked={}, adv_drop_orig={},
                                 per_semantic={}, mean_heads_marked=float(cm.mean()), mean_heads_orig=float(co.mean()),
                                 mean_K_heads_marked=float(hm.mean()), mean_K_heads_orig=float(ho.mean()))
            for m in range(1, k + 1):
                E["tpr"][m] = wilson(int((hm >= m).sum()), n)
                E["tpr_orig"][m] = wilson(int((ho >= m).sum()), n)
                E["tpr_src"][m] = {s: wilson(int((hm[src == s] >= m).sum()), int((src == s).sum())) for s in sources}
                E["tpr_orig_src"][m] = {s: wilson(int((ho[src == s] >= m).sum()), int((src == s).sum())) for s in sources}
            for m in range(1, 11):
                E["adv_drop_marked"][m] = wilson(int((cm >= m).sum()), n)
                E["adv_drop_orig"][m] = wilson(int((co >= m).sum()), n)
            for j, c in enumerate(cids):
                sel = Km[:, j]
                E["per_semantic"][c] = dict(n=int(sel.sum()), recall=wilson(int(Fm[sel, j].sum()), int(sel.sum())),
                                            orig=wilson(int(Fo[sel, j].sum()), int(sel.sum())))
    # ---------------------------------------------------------------- markdown
    cond = ""
    if SUM:
        cond = ("**TPR is conditional on successful planting**: a slot counts only if Qwen confirmed every planted semantic "
                "(s7_plant.py). Kept / slots tried: "
                + ", ".join(f"{n} {d['kept']:,}/{d['slots_tried']:,} ({d['slots_confirmed'] / max(d['slots_tried'], 1) * 100:.0f}% confirmed, "
                            f"{d['dropped']:,} dropped)" for n, d in SUM["sets"].items()) + ".")
    md = ["# Step 7: vendor catch rate (TPR) on marked test messages", "", cond, "",
          f"Marked sets planted from test_marked_src (never used for training, threshold fitting or model choice): "
          + ", ".join(f"eval_k{k} {M['n'][k]:,} ({', '.join(f'{s} {v:,}' for s, v in M['per_source_n'][k].items())})" for k in (5, 7, 9)) + ".",
          f"Detector {M['model']}; per-semantic thresholds from step5/thresholds.json ({T['fit_on']}).",
          "TPR = share of marked messages with >= m of their own key K's heads firing (Wilson 95% CI). "
          "'before planting' = the same rule, same K, on the original message the rewrite was made from. "
          "Vendor false matches and the unmarked drop rate are the step-6 numbers on 98,778 unmarked test messages "
          "(results/step6/test_unmarked_report.md). Adversary drop of marked = share of marked messages with >= m of the 30 heads firing.",
          ""]
    md += ["## Operating point k=5, m=4", "",
           "| per-semantic threshold | TPR on marked | TPR before planting (same K) | vendor false matches (unmarked) | "
           "adversary drops marked (>= 4 of 30) | adversary drops unmarked (>= 4 of 30) | criterion 1 at this level |",
           "|---|---|---|---|---|---|---|"]
    for lev, L in M["levels"].items():
        E = L["5"]; v = UM["levels"][lev]["vendor"]["5"]["4"]; ad = UM["levels"][lev]["adversary"]["4"]["all"]
        tp = E["tpr"][4]
        crit = ("passes" if (v[0] < 0.01 and tp[0] >= 0.80) else "fails") if v[0] < 0.01 else "n/a (false matches >= 1%)"
        md.append(f"| {float(lev) * 100:g}% | {pct(tp)} | {pct(E['tpr_orig'][4])} | {v[0] * 100:.3f}% [{v[1] * 100:.3f}, {v[2] * 100:.3f}] | "
                  f"{pct(E['adv_drop_marked'][4])} | {ad[0] * 100:.1f}% [{ad[1] * 100:.1f}, {ad[2] * 100:.1f}] | {crit} |")
    # best (k, m) per level with false matches < 1%
    md += ["", "## Over all (k, m): highest TPR with vendor false matches < 1% on unmarked", "",
           "| threshold | k | m | TPR on marked | vendor false matches | adversary drops unmarked | adversary drops marked |", "|---|---|---|---|---|---|---|"]
    for lev, L in M["levels"].items():
        best = None
        for k in (5, 7, 9):
            for m in range(1, k + 1):
                v = UM["levels"][lev]["vendor"][str(k)][str(m)]
                if v[0] < 0.01 and (best is None or L[str(k)]["tpr"][m][0] > best[2][0]): best = (k, m, L[str(k)]["tpr"][m], v)
        if best:
            k, m, tp, v = best; ad = UM["levels"][lev]["adversary"][str(m)]["all"] if str(m) in UM["levels"][lev]["adversary"] else [float("nan")] * 3
            md.append(f"| {float(lev) * 100:g}% | {k} | {m} | {pct(tp)} | {v[0] * 100:.3f}% | {ad[0] * 100:.1f}% | {pct(L[str(k)]['adv_drop_marked'].get(m, [float('nan')] * 3))} |")
    for lev, L in M["levels"].items():
        md += ["", f"## Threshold level {float(lev) * 100:g}% calib FPR", ""]
        for k in (5, 7, 9):
            E = L[str(k)]; sources = list(M["per_source_n"][k])
            md += [f"### k={k} (mean K heads firing: marked {E['mean_K_heads_marked']:.2f}, before planting {E['mean_K_heads_orig']:.2f} of {k}; "
                   f"all 30: marked {E['mean_heads_marked']:.2f}, before {E['mean_heads_orig']:.2f})", "",
                   "| m | TPR marked | TPR before planting | " + " | ".join(f"TPR {s}" for s in sources) + " | "
                   + " | ".join(f"before {s}" for s in sources) + " | vendor false matches (unmarked) | adversary drops marked | adversary drops before planting | adversary drops unmarked |",
                   "|---|---|---|" + "---|" * (2 * len(sources)) + "---|---|---|---|"]
            for m in range(1, k + 1):
                v = UM["levels"][lev]["vendor"][str(k)][str(m)]
                adu = UM["levels"][lev]["adversary"].get(str(m), {}).get("all")
                adutxt = f"{adu[0] * 100:.1f}%" if adu else "-"
                md.append(f"| {m} | {pct(E['tpr'][m])} | {pct(E['tpr_orig'][m])} | "
                          + " | ".join(f"{E['tpr_src'][m][s][0] * 100:.1f}%" for s in sources) + " | "
                          + " | ".join(f"{E['tpr_orig_src'][m][s][0] * 100:.1f}%" for s in sources)
                          + f" | {v[0] * 100:.3f}% | {pct(E['adv_drop_marked'][m])} | {pct(E['adv_drop_orig'][m])} | {adutxt} |")
            md.append("")
        # per-semantic recall (pool over k)
        md += [f"### Per-semantic recall on the planted semantic, level {float(lev) * 100:g}% (pooled over k=5,7,9)", "",
               "| semantic | n planted | head fires on rewrite | head fires on original (same messages) | calib FPR target |", "|---|---|---|---|---|"]
        rec = []
        for c in cids:
            n = sum(L[str(k)]["per_semantic"][c]["n"] for k in (5, 7, 9))
            hit = sum(round(L[str(k)]["per_semantic"][c]["recall"][0] * L[str(k)]["per_semantic"][c]["n"]) for k in (5, 7, 9) if L[str(k)]["per_semantic"][c]["n"])
            ho = sum(round(L[str(k)]["per_semantic"][c]["orig"][0] * L[str(k)]["per_semantic"][c]["n"]) for k in (5, 7, 9) if L[str(k)]["per_semantic"][c]["n"])
            rec.append((wilson(hit, n), wilson(ho, n), c, n))
        L["per_semantic_pooled"] = {c: dict(n=n, recall=r, orig=o) for r, o, c, n in rec}
        for r, o, c, n in sorted(rec, key=lambda x: -x[0][0]):
            md.append(f"| {names.get(c, c)} | {n} | {pct(r)} | {pct(o)} | {float(lev) * 100:g}% |")
    if SUM:
        md += ["", "## Planting summary", "", f"Labelled candidate pool: {SUM['labelled_pool']:,} of 25,006 test_marked_src messages "
               f"({SUM['labelled_per_source']}). Sources used: {SUM['sources_used_total']:,}; used in more than one set: {SUM['sources_in_more_than_one_set']}.", "",
               "| set | slots tried | confirmed | kept | dropped (rate) | drop reasons | kept at attempt 1/2/3/4 | kept with a K semantic already present | median words rewrite/original |",
               "|---|---|---|---|---|---|---|---|---|"]
        for s, d in SUM["sets"].items():
            ka = d["kept_attempt"]
            md.append(f"| {s} | {d['slots_tried']} | {d['slots_confirmed']} | {d['kept']} | {d['dropped']} ({d['drop_rate'] * 100:.1f}%) | {d['drop_reasons']} | "
                      f"{'/'.join(str(ka.get(str(i), ka.get(i, 0))) for i in (1, 2, 3, 4))} | {d['kept_already_present']} | {d['word_ratio_median']:.2f} |")
    if os.path.exists(a.gemma):
        G = json.load(open(a.gemma))
        md += ["", "## Gemma-4 check (10% sample of kept messages; Qwen alone decides drops)", "", G.get("summary_md", "")]
    else:
        md += ["", "Gemma-4 check: see results/step7_marked/gemma_agreement.md (separate job; not finished when this report was written)."]
    json.dump(M, open(os.path.join(a.res, "marked_metrics.json"), "w"), indent=1)
    open(os.path.join(a.res, "marked_report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:20]))


if __name__ == "__main__":
    main()
