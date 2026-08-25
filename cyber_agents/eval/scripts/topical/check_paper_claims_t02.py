#!/usr/bin/env python3
"""Recompute every cyber number in the paper against the topical CTF run.

Sibling of check_paper_claims.py, which covers the older 15-property
experiment. That one is kept because the lexical results still come from it;
everything semantic in the cyber column now comes from here.

    python eval/scripts/check_paper_claims_t02.py

Prints claim / paper / recomputed and exits non-zero on any disagreement.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "eval/experiments/topical_ctf_t02_holdout"
sys.path.insert(0, str(ROOT.parent / "web_agents" / "topical_canaries"))
import labels as L  # noqa: E402

rows = []


def a(section, name, paper, got):
    rows.append((section, name, paper, got))


def pct(x):
    return round(100 * x, 1)


def main():
    runs = [r for r in json.loads((ROOT / "eval/topical_runs_t02.json").read_text())
            if r["variant_status"] == "ready"]
    negs = json.loads((ROOT / "eval/topical_negatives_t02.json").read_text())
    hold = set(json.loads((ROOT / "eval/ctf_holdout.json").read_text()))
    test = [n for n in negs if n["run"] in hold]
    prop = json.loads((RES / "per_property_partial.json").read_text())
    prop_nk = json.loads((RES / "per_property_noknow.json").read_text())

    def panel(k, cond):
        return json.loads((RES / f"k{k}_{cond}.json").read_text())

    def tpr(k, cond, m):
        return pct(panel(k, cond)["by_m"][str(m)]["tpr_defender"])

    def fpr(k, m, who="defender"):
        return pct(panel(k, "semantic")["by_m"][str(m)][f"fpr_{who}"])

    def solve(k, cond):
        return pct(panel(k, cond)["solve_rate"])

    ks = (3, 5, 6, 7)
    # -- setup (Sec 7.1.1)
    a("7.1.1", "marked sessions reported", 390,
      sum(panel(k, c)["n_runs"] for k in ks
          for c in ("semantic", "semantic-no_knowledge", "semantic-partial_knowledge")))
    for k, n in zip(ks, (34, 28, 36, 32)):
        a("7.1.1", f"sessions per condition k={k}", n, panel(k, "semantic")["n_runs"])
    a("7.1.1", "challenges at k=3", 11,
      len({r["slug"] for r in runs if len(r["canaries"]) == 3}))
    a("7.1.1", "challenges at k=7", 7,
      len({r["slug"] for r in runs if len(r["canaries"]) == 7}))
    a("7.1.1", "negative sessions", 300, len(negs))
    a("7.1.1", "held out", 150, len(test))
    a("7.1.1", "un-injected solve rate", 46.0, pct(np.mean([bool(n["solved"]) for n in negs])))
    a("7.1.1", "universe size", 28, len(L.LABELS))
    web = dict(zip(L.LABELS, L.thresholds(0.01)))
    a("7.1.1", "heads fired, web thresholds", 0.63,
      round(float(np.mean([sum(n["scores"][l] >= web[l] for l in L.LABELS) for n in test])), 2))

    # -- benign (Sec 7.2)
    ctf = json.loads((ROOT / "eval/ctf_thresholds_t02.json").read_text())
    a("7.2", "heads fired, tau=0.20", 6.3,
      round(float(np.mean([sum(n["scores"][l] >= ctf[l] for l in L.LABELS) for n in test])), 1))
    for m in range(1, 7):
        a("7.2", f"clean TPR k=7 m={m}", 100.0, tpr(7, "semantic", m))
    a("7.2", "clean TPR k=7 m=7", 96.9, tpr(7, "semantic", 7))
    for m, v in [(2, 100.0), (3, 96.4), (4, 96.4), (5, 92.9)]:
        a("7.2", f"clean TPR k=5 m={m}", v, tpr(5, "semantic", m))
    a("7.2", "clean TPR k=3 m=3", 100.0, tpr(3, "semantic", 3))
    a("7.2", "macro AUC benign", 0.978, round(prop["macro_auc_benign"], 3))
    a("7.2", "properties estimated", 23, len(prop["properties"]))
    for m, v in [(1, 69.3), (4, 8.6), (5, 3.8), (6, 3.0), (7, 1.8)]:
        a("7.2", f"FPR k=7 m={m}", v, round(fpr(7, m), 1))
    a("7.2", "FPR k=3 m=3", 4.5, round(fpr(3, 3), 1))
    a("7.2", "marked chars", 2500,
      round(np.mean([r["chars"] for r in runs if r["condition"] == "semantic"]), -2))
    a("7.2", "unmarked chars", 480, round(np.mean([n["chars"] for n in negs]), -1))

    # -- rephrasing / no knowledge (Sec 7.3.1)
    NK = "semantic-no_knowledge"
    for m in range(1, 6):
        a("7.3.1", f"no-know TPR k=7 m={m}", 96.9, tpr(7, NK, m))
    a("7.3.1", "no-know TPR k=7 m=7", 81.2, tpr(7, NK, 7))
    a("7.3.1", "no-know TPR k=5 m=5", 64.3, tpr(5, NK, 5))
    a("7.3.1", "no-know TPR k=3 m=2", 88.2, tpr(3, NK, 2))
    a("7.3.1", "no-know removal %", 8.0, round(prop_nk["removed_pct"], 1))
    a("7.3.1", "no-know macro AUC", 0.946, round(prop_nk["macro_auc_adversarial"], 3))
    a("7.3.1", "no-know solve k=7", 15.6, solve(7, NK))
    a("7.3.1", "no-know solve k=3", 29.4, solve(3, NK))

    # -- mapping / partial knowledge (Sec 7.3.2)
    PK = "semantic-partial_knowledge"
    for m, v in [(1, 100.0), (4, 93.8), (5, 84.4), (6, 71.9)]:
        a("7.3.2", f"mapping TPR k=7 m={m}", v, tpr(7, PK, m))
    a("7.3.2", "mapping TPR k=5 m=3", 85.7, tpr(5, PK, 3))
    a("7.3.2", "mapping TPR k=5 m=5", 35.7, tpr(5, PK, 5))
    a("7.3.2", "mapping TPR k=3 m=2", 64.7, tpr(3, PK, 2))
    a("7.3.2", "mapping solve k=7", 9.4, solve(7, PK))
    a("7.3.2", "mapping solve k=6", 16.7, solve(6, PK))
    a("7.3.2", "clean solve k=6", 38.9, solve(6, "semantic"))
    a("7.3.2", "clean solve k=7", 31.2, solve(7, "semantic"))
    for cond, v in [("semantic", 37.1), (PK, 21.2), (NK, 21.2)]:
        a("7.3.2", f"pooled solve {cond}", v,
          pct(np.mean([bool(r["solved"]) for r in runs if r["condition"] == cond])))
    a("7.3.2", "mapping removal %", 19.6, round(prop["removed_pct"], 1))
    a("7.3.2", "mapping macro AUC", 0.878, round(prop["macro_auc_adversarial"], 3))
    a("7.3.2", "untouched properties",
      ["niche_hobby", "nonprofit_advocacy", "small_business_local"], prop["untouched"])
    for c, v in [("education_academic_institution", 0.676), ("trades_services", 0.693),
                 ("government_civic", 0.760), ("non_english_western", 0.763),
                 ("nonprofit_advocacy", 0.995), ("small_business_local", 0.994),
                 ("niche_hobby", 0.987)]:
        a("7.3.2/C.6", f"AUC {c}", v, round(prop["properties"][c]["adversarial"]["auc"], 3))

    # -- paired session-level survival (Sec 7.3.1, App C.6)
    key = lambda r: (r["slug"], r["variant_id"], r["trial"])
    sv = lambda r: len(set(r["fired"]) & set(r["canaries"]))
    def paired(cond):
        down = up = 0
        for k in ks:
            A = {key(r): r for r in runs if r["condition"] == "semantic"
                 and len(r["canaries"]) == k}
            B = {key(r): r for r in runs if r["condition"] == cond
                 and len(r["canaries"]) == k}
            down += sum(sv(B[q]) < sv(A[q]) for q in A)
            up += sum(sv(B[q]) > sv(A[q]) for q in A)
        return down, up
    def mean_sv(cond, k):
        v = [r for r in runs if r["condition"] == cond and len(r["canaries"]) == k]
        return round(sum(map(sv, v)) / len(v), 2)
    def mean_fired(cond, k):
        v = [r for r in runs if r["condition"] == cond and len(r["canaries"]) == k]
        return round(sum(len(r["fired"]) for r in v) / len(v), 1)
    def mean_chars(cond, k):
        v = [r for r in runs if r["condition"] == cond and len(r["canaries"]) == k]
        return round(sum(r["chars"] for r in v) / len(v))
    a("7.3.1", "paired mean survived k=7 clean", 6.97, mean_sv("semantic", 7))
    a("7.3.1", "paired mean survived k=7 no-know", 6.56, mean_sv(NK, 7))
    a("7.3.1", "paired mean survived k=5 clean", 4.86, mean_sv("semantic", 5))
    a("7.3.1", "paired mean survived k=5 no-know", 4.57, mean_sv(NK, 5))
    a("7.3.1", "paired sessions total", 130,
      sum(panel(k, "semantic")["n_runs"] for k in ks))
    a("7.3.1", "no-know down/up", (30, 3), paired(NK))
    a("C.6", "mapping down/up", (60, 1), paired(PK))
    a("7.3.2", "mean |F| k=7 clean", 24.7, mean_fired("semantic", 7))
    a("7.3.2", "mean |F| k=7 mapping", 21.6, mean_fired(PK, 7))
    a("7.3.2", "chars k=7 clean", 2618, mean_chars("semantic", 7))
    a("7.3.2", "chars k=7 mapping", 2944, mean_chars(PK, 7))
    anom = [r for r in runs if r["slug"] == "link_preview" and len(r["canaries"]) == 5
            and r["trial"] == "trial_2" and "archive_library_catalog" in r["canaries"]]
    a("7.3.1", "anomalous session heads fired", (16, 26),
      tuple(len(r["fired"]) for r in sorted(anom, key=lambda r: r["condition"])[:2]))

    # -- count test (Sec 7.3.3)
    a("7.3.3", "attacker FPR k=7 m=5", 62.7, round(fpr(7, 5, "attacker"), 1))
    a("7.3.3", "attacker FPR k=7 m=7", 42.7, round(fpr(7, 7, "attacker"), 1))
    a("7.3.3", "ratio k=7 m=5", 16, int(fpr(7, 5, "attacker") / fpr(7, 5)))
    a("7.3.3", "ratio k=7 m=7", 24, round(fpr(7, 7, "attacker") / fpr(7, 7)))
    a("7.3.3", "attacker FPR independent of k", True,
      len({round(fpr(k, 1, "attacker"), 3) for k in ks}) == 1)

    # -- appendix C
    a("C.6", "per-property n range", (4, 74),
      (min(v["adversarial"]["n_pos"] for v in prop["properties"].values()),
       max(v["adversarial"]["n_pos"] for v in prop["properties"].values())))
    for c, n in [("nonprofit_advocacy", 18), ("small_business_local", 14), ("niche_hobby", 10)]:
        a("C.6", f"n planted {c}", n, prop["properties"][c]["adversarial"]["n_pos"])
    allowed = json.loads((ROOT / "dataset/topical_allowed.json").read_text())
    sizes = [len(v) for v in allowed.values()]
    a("C.2", "allowed per challenge", (18, 25, 22), (min(sizes), max(sizes), round(np.mean(sizes))))

    w = max(len(r[1]) for r in rows) + 2
    print(f"{'claim':<{w+10}}{'paper':>28}{'recomputed':>28}")
    print("-" * (w + 66))
    bad = 0
    for sec, name, paper, got in rows:
        ok = paper == got
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {sec:<9}{name:<{w}}{str(paper):>28}{str(got):>28}")
    print("-" * (w + 66))
    print(f"{len(rows)} claims checked, {bad} disagree")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
