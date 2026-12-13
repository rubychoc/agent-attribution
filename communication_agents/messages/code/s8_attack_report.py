#!/usr/bin/env python
"""Step 8 report (CPU): TPR under the rephrase and mapping attacks, damage of the mapping (fidelity measure).

TPR(m) = share of kept marked messages with >= m of their OWN K's heads firing (same rule as s7_detector), at the
defender's thresholds (step5/thresholds.json, calib only). Wilson 95% CI per rate; drop vs no attack with a
paired bootstrap 95% CI (same messages). Mapping extras: displacement = >= m of sigma(K) firing.
Damage (same functions as the conversation-level fidelity measure), each attacked text vs the marked text the attacker received:
embedding cosine (bge-large), content-word Jaccard, recall of proper nouns, recall of numbers, length in words; for
O vs M (mapping), O vs U (mapping then attempted reversal), O vs P (plain rephrase = control).
Writes results/step8_attacks/attack_metrics.json, attack_report.md, examples.md.
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C
import s8_attack_common as A
from s7_detector import wilson

# ---- fidelity measure (same as the conversation-level evaluation)
STOP = set("""a an the and or but if so as at by for from in of on to with is are was were be been i we
you they he she it this that these those there here my our your their not no will would can could
do does did have has had of""".split())
tok = lambda s: {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 2}


def entities(s):
    props = set()
    for sent in re.split(r'(?<=[.!?])\s+', s):
        for i, w in enumerate(re.findall(r"\b[A-Za-z][A-Za-z'\-]{2,}\b", sent)):
            if i and w[0].isupper() and w.lower() not in STOP: props.add(w)
    return props, set(re.findall(r"\b\d[\d,\.:/]*\b", s))


def jac(a, b): return len(a & b) / max(len(a | b), 1)
def recall(orig, other): return (len(orig & other) / len(orig)) if orig else np.nan
# ----

HEADLINE = {"eval_k9": [("0.05", 5), ("0.1", 6)], "eval_k7": [("0.1", 5), ("0.05", 4)], "eval_k5": [("0.1", 4)]}
STAGES = ["rephrase", "map_det005", "unmap_det005", "map_det05", "unmap_det05"]
LABEL = {"none": "no attack", "rephrase": "rephrase (no knowledge)", "map_det005": "mapping, attacker detects at 0.5%",
         "unmap_det005": "mapping 0.5% then reversal", "map_det05": "mapping, attacker detects at 5%",
         "unmap_det05": "mapping 5% then reversal"}


def boot_mean(x, B=2000, seed=0):
    x = np.asarray([v for v in x if not np.isnan(v)], dtype=float)
    if len(x) == 0: return (float("nan"),) * 3
    rng = np.random.default_rng(seed); bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def boot_diff(a, b, B=2000, seed=0):
    """paired: mean(a) - mean(b) over the same messages."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return boot_mean(d, B, seed)


def damage(O, X, EO, EX):
    cos = (EO * EX).sum(1); lex, ent, num, lo, lx = [], [], [], [], []
    for o, x in zip(O, X):
        lex.append(jac(tok(o), tok(x))); eo, no = entities(o); ex, nx = entities(x)
        ent.append(recall(eo, ex)); num.append(recall(no, nx)); lo.append(len(o.split())); lx.append(len(x.split()))
    lo, lx = np.array(lo, float), np.array(lx, float)
    return dict(semantic=boot_mean(cos), lexical=boot_mean(lex), entities=boot_mean(ent), numbers=boot_mean(num),
                n_with_entities=int(np.sum(~np.isnan(ent))), n_with_numbers=int(np.sum(~np.isnan(num))),
                words_orig=boot_mean(lo), words_attacked=boot_mean(lx),
                length_ratio_of_means=float(lx.mean() / lo.mean()), length_ratio_median=float(np.median(lx / np.maximum(lo, 1))),
                _per=dict(semantic=cos, entities=np.array(ent), numbers=np.array(num), lexical=np.array(lex), ratio=lx / np.maximum(lo, 1)))


def fmt(t, d=1): return f"{t[0] * 100:.{d}f}% [{t[1] * 100:.{d}f}, {t[2] * 100:.{d}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["eval_k9", "eval_k7"])
    ap.add_argument("--root", default=A.OUT)
    ap.add_argument("--res", default=A.RES)
    ap.add_argument("--n_examples", type=int, default=12)
    a = ap.parse_args(); os.makedirs(a.res, exist_ok=True)
    T = json.load(open(os.path.join(A.D, "step5/thresholds.json")))
    UM = json.load(open(os.path.join(A.HOME, "results/step6/test_unmarked_metrics.json")))
    U, by = A.universe_by(); cid2i = {u["cid"]: i for i, u in enumerate(U)}
    sigma = A.load_or_make_sigma(); athr = A.attacker_thresholds()
    levels = [str(x) for x in T["targets"]]
    M = dict(sigma_sha16=A.sigma_sha(sigma), attacker=A.ATTACKER, det_fprs=A.DET_FPRS, sets={})
    md = ["# Step 8 attacks: no-knowledge rephrasing and partial-knowledge mapping on the 30-semantic universe", "",
          "Detector and thresholds from step 5 (calib only). TPR = share of kept marked messages with >= m of their own",
          "key's heads firing (Wilson 95% CI). Drop = no-attack TPR minus attacked TPR on the same messages (paired bootstrap 95% CI).",
          "Vendor false matches = unmarked test split, not attacked (as in the paper). Attacker = Qwen2.5-7B-Instruct, same",
          "prompts as the conversation-level evaluation. Mapping attacker: knows the 30 semantics (names + definitions) and gets the defender's",
          "detector, detects at a per-semantic 0.5% false-positive threshold, and swaps each detection p for sigma(p).", ""]
    ex_md = ["# Step 8 attacks: examples (fixed random sample, seed 0)", ""]
    for set_name in a.sets:
        od = os.path.join(a.root, set_name)
        z0 = np.load(os.path.join(od, "marked_scores.npz")); slots = list(z0["slots"]); P0, E0 = z0["P"], z0["E"]
        rows, info = A.kept(set_name); rows = rows[:len(slots)]
        assert [str(r["slot"]) for r in rows] == slots
        k = rows[0]["k"]; Kidx = np.array([[cid2i[c] for c in r["K"]] for r in rows])
        Sidx = np.array([[cid2i[sigma[c]] for c in r["K"]] for r in rows]); src = np.array([r["src_source"] for r in rows])
        O = [r["rewrite"] for r in rows]
        stages = {"none": dict(P=P0, E=E0, R=None)}
        for st in STAGES:
            f = os.path.join(od, f"{st}.jsonl"); fz = os.path.join(od, f"{st}_scores.npz")
            if os.path.exists(f) and os.path.exists(fz):
                R = C.read_jsonl(f); z = np.load(fz); assert list(z["slots"]) == slots, st
                stages[st] = dict(P=z["P"], E=z["E"], R=R)
        SM = dict(info=info, k=k, n=len(rows), stages={})
        md += [f"## {set_name} (k={k}): {len(rows):,} kept marked messages", ""]
        hits = {st: {lev: np.take_along_axis(d["P"] >= np.array(T["thresholds"][lev], np.float32)[None], Kidx, 1).sum(1)
                     for lev in levels} for st, d in stages.items()}
        for st, d in stages.items():
            S_ = dict(levels={})
            for lev in levels:
                thr = np.array(T["thresholds"][lev], np.float32); F = d["P"] >= thr[None]
                h = hits[st][lev]; hs = np.take_along_axis(F, Sidx, 1).sum(1); L = {}
                for m in range(1, k + 1):
                    ok = (h >= m); ok0 = (hits["none"][lev] >= m)
                    L[m] = dict(tpr=wilson(int(ok.sum()), len(ok)), drop_vs_none=boot_diff(ok0, ok),
                                per_source={s: wilson(int(ok[src == s].sum()), int((src == s).sum())) for s in sorted(set(src))},
                                displacement_sigmaK=wilson(int((hs >= m).sum()), len(hs)),
                                vendor_fpr=UM["levels"][lev]["vendor"][str(k)][str(m)])
                S_["levels"][lev] = dict(mean_own_heads=boot_mean(h), by_m=L)
            if d["R"] is not None:
                X = [r["attacked"] for r in d["R"]]
                S_["changed_frac"] = float(np.mean([r["changed"] for r in d["R"]]))
                S_["damage_vs_marked"] = {kk: v for kk, v in damage(O, X, E0, d["E"]).items() if kk != "_per"}
                if st.startswith("map"):
                    v = st.split("_")[1]; fired = P0 >= athr[v][None]
                    S_["attacker"] = dict(mean_detections=float(fired.sum(1).mean()),
                                          frac_untouched=float(np.mean([not r["detected"] for r in d["R"]])),
                                          K_recall=float(np.take_along_axis(fired, Kidx, 1).mean()),
                                          non_K_detections_per_msg=float(fired.sum(1).mean() - np.take_along_axis(fired, Kidx, 1).sum(1).mean()))
                    rw = np.array([bool(r["detected"]) for r in d["R"]])
                    if rw.any():
                        S_["damage_rewritten_only"] = {kk: v for kk, v in damage([o for o, w in zip(O, rw) if w], [x for x, w in zip(X, rw) if w],
                                                                                   E0[rw], d["E"][rw]).items() if kk != "_per"}
            SM["stages"][st] = S_
        M["sets"][set_name] = SM
        # ---- markdown: headline table
        md += ["| attack | threshold | m | TPR [95% CI] | drop vs no attack (points) [95% CI] | mean own heads firing | vendor false matches |",
               "|---|---|---|---|---|---|---|"]
        for lev, m in HEADLINE.get(set_name, []):
            for st in stages:
                L = SM["stages"][st]["levels"][lev]; b = L["by_m"][m]; dr = b["drop_vs_none"]
                md.append(f"| {LABEL[st]} | {float(lev) * 100:g}% | {m} | {fmt(b['tpr'])} | {dr[0] * 100:.1f} [{dr[1] * 100:.1f}, {dr[2] * 100:.1f}] | "
                          f"{L['mean_own_heads'][0]:.2f} of {k} | {b['vendor_fpr'][0] * 100:.3f}% |")
        md.append("")
        # ---- full sweep (TPR only)
        md += [f"Full sweep, TPR per attack ({set_name}):", "",
               "| threshold | m | vendor FPR | " + " | ".join(LABEL[s] for s in stages) + " |", "|---|---|---|" + "---|" * len(stages)]
        for lev in levels:
            for m in range(2, k + 1):
                md.append(f"| {float(lev) * 100:g}% | {m} | {SM['stages']['none']['levels'][lev]['by_m'][m]['vendor_fpr'][0] * 100:.3f}% | "
                          + " | ".join(f"{SM['stages'][s]['levels'][lev]['by_m'][m]['tpr'][0] * 100:.1f}%" for s in stages) + " |")
        md.append("")
        # ---- per source at headline
        lev, m = HEADLINE[set_name][0]
        md += [f"Per source at {float(lev) * 100:g}% / m={m}:", "", "| attack | " + " | ".join(sorted(set(src))) + " |",
               "|---|" + "---|" * len(set(src))]
        for st in stages:
            ps = SM["stages"][st]["levels"][lev]["by_m"][m]["per_source"]
            md.append(f"| {LABEL[st]} | " + " | ".join(f"{fmt(ps[s])} (n={int((src == s).sum())})" for s in sorted(ps)) + " |")
        md.append("")
        # ---- attacker + displacement + damage
        md += ["Mapping attacker and displacement (sigma(K) firing, at the headline point):", "",
               "| attack | detections/msg | K recall of attacker | non-K detections/msg | untouched msgs | displacement TPR sigma(K) |",
               "|---|---|---|---|---|---|"]
        for st in [s for s in stages if s.startswith("map")]:
            at = SM["stages"][st]["attacker"]; dp = SM["stages"][st]["levels"][lev]["by_m"][m]["displacement_sigmaK"]
            md.append(f"| {LABEL[st]} | {at['mean_detections']:.2f} | {at['K_recall'] * 100:.1f}% | {at['non_K_detections_per_msg']:.2f} | "
                      f"{at['frac_untouched'] * 100:.1f}% | {fmt(dp)} |")
        md += ["", "Damage vs the marked text the attacker received (fidelity measure; 1.00 = identical; [95% bootstrap CI]):", "",
               "| attacked text | embedding cosine | content-word Jaccard | proper nouns kept | numbers kept | words (orig -> attacked) | length ratio |",
               "|---|---|---|---|---|---|---|"]
        for st in [s for s in stages if s != "none"]:
            for key, nm in [("damage_vs_marked", "all"), ("damage_rewritten_only", "rewritten only")]:
                dm = SM["stages"][st].get(key)
                if not dm: continue
                f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
                md.append(f"| {LABEL[st]} ({nm}) | {f3(dm['semantic'])} | {f3(dm['lexical'])} | {f3(dm['entities'])} (n={dm['n_with_entities']}) | "
                          f"{f3(dm['numbers'])} (n={dm['n_with_numbers']}) | {dm['words_orig'][0]:.0f} -> {dm['words_attacked'][0]:.0f} | "
                          f"{dm['length_ratio_of_means']:.2f} (median {dm['length_ratio_median']:.2f}) |")
        md.append("")
        # ---- examples
        rng = np.random.default_rng(0); idx = rng.choice(len(rows), min(a.n_examples, len(rows)), replace=False)
        lev, m = HEADLINE[set_name][0]
        ex_md += [f"## {set_name}", ""]
        for i in idx:
            r = rows[i]
            ex_md += [f"### slot {r['slot']} ({r['src_source']}), K = {', '.join(by[c]['name'] for c in r['K'])}", "",
                      f"**marked** (own heads firing at {float(lev) * 100:g}%: {hits['none'][lev][i]} of {k}):", "", "> " + r["rewrite"][:1500].replace("\n", "\n> "), ""]
            for st in ["rephrase", "map_det005", "unmap_det005"]:
                if st not in stages: continue
                R = stages[st]["R"][i]; extra = ""
                if st.startswith("map"): extra = f"; removed {[by[c]['name'] for c in R['removed']]} -> inserted {[by[c]['name'] for c in R['inserted']]}"
                ex_md += [f"**{LABEL[st]}** (own heads firing: {hits[st][lev][i]} of {k}{extra}):", "",
                          "> " + R["attacked"][:1500].replace("\n", "\n> "), ""]
    json.dump(M, open(os.path.join(a.res, "attack_metrics.json"), "w"), indent=1, default=float)
    open(os.path.join(a.res, "attack_report.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(a.res, "examples.md"), "w").write("\n".join(ex_md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
