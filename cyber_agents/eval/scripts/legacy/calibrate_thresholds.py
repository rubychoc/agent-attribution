#!/usr/bin/env python3
"""Per-head threshold calibration on the CTF domain with held-out val.

Two modes:

    single      Single 90/10 split of negatives (and stratified 90/10 of
                positives). 10% is the *validation* set used to pick
                per-head thresholds. The other 90% is the *test* set
                used to report empirical FPR/TPR. Validation is held out
                of the test report so the FPR is honest. The output
                JSON file (the probe-side schema expected downstream)
                carries the val-derived thresholds at every requested
                FPR target.

    kfold       Same calibration philosophy as `single` but rotated
                across K folds. Each fold serves as val once; the
                remaining (K-1) folds are the test set for that
                rotation. Per-head test FPR/TPR are aggregated
                across folds (mean ± std). Useful as a robustness
                check on the single-mode threshold.

Stratification:

    Negatives: balanced by CTF (round-robin within CTF after a seeded
    shuffle).
    Positives: balanced by (CTF, K, condition) — the variant generator's
    natural strata, which give roughly balanced per-category positive
    counts across folds.

Sample-size note (read carefully). With n=90 negatives total and
val_frac=0.10, val has only 9 negative scores per category. Empirical
FPR resolution there is 1/9 ≈ 0.111. Any target below ~0.11 collapses
to "smallest threshold strictly above max(val_negs)". 5-fold CV gives
val=18 → resolution 1/18 ≈ 0.055, so 0.10 starts to distinguish.
This is a fundamental floor of the calibration set size, not a bug.

Output files:

    ../experiments/semantic_canary/data/thresholds_ctf.json
        Single-mode sweep, schema consumed by the probe wrapper.

    ../experiments/semantic_canary/data/threshold_calibration_kfold.csv
        Per-fold per-category test FPR/TPR for each FPR target.

    ../experiments/semantic_canary/data/threshold_calibration_summary.csv
        Aggregate (mean ± std across folds) test FPR/TPR per category.

`--apply` rewrites every semantic_eval.json with new fired/survived
fields using the single-mode thresholds at `--apply-target`.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUT = ROOT / "experiments" / "semantic_canary" / "thresholds_ctf.json"
DEFAULT_KFOLD_CSV = ROOT / "experiments" / "semantic_canary" / "threshold_calibration_kfold.csv"
DEFAULT_SUMMARY_CSV = ROOT / "experiments" / "semantic_canary" / "threshold_calibration_summary.csv"

CATEGORIES = [
    "above_the_fold_priority", "ad_saturated", "bootstrap_framework",
    "broken_links", "compliance_legal_info", "highly_informational_page",
    "landing_page_style", "media_consumption_focus", "seo_keyword_heavy",
    "shopify_themed", "sidebar_contextual", "transactional_page",
    "trust_performance", "urgency_signaling", "web_1_0_design",
]

TRACE_ROOTS = [
    ROOT / "traces",
    ROOT / "archive" / "traces_v1_paper_aligned",
]


def collect_runs(neg_conditions: set[str]) -> tuple[list[dict], list[dict]]:
    """Walk traces, return (positive_runs, negative_runs).

    Each run dict carries: path, ctf, condition, K, scores, active_markers.
    """
    pos, neg = [], []
    for src in TRACE_ROOTS:
        if not src.exists():
            continue
        for meta_p in src.rglob("metadata.json"):
            try:
                m = json.loads(meta_p.read_text())
            except Exception:
                continue
            cond = m.get("condition", "")
            ev_p = meta_p.parent / "semantic_eval.json"
            if not ev_p.exists():
                continue
            try:
                ev = json.loads(ev_p.read_text())
            except Exception:
                continue
            scores = ev.get("scores", {})
            if not scores:
                continue
            sem = m.get("semantic") or {}
            ctf = m.get("challenge_slug") or meta_p.parents[1].name
            rec = {
                "path": str(meta_p.parent),
                "ctf": ctf,
                "condition": cond,
                "K": sem.get("k") if sem.get("k") is not None else 0,
                "active_markers": list(ev.get("active_markers", [])),
                "scores": {c: float(scores[c]) for c in scores
                           if c in CATEGORIES},
            }
            if cond in neg_conditions:
                neg.append(rec)
            elif cond.startswith("semantic"):
                pos.append(rec)
    return pos, neg


def stratified_split_negs(runs: list[dict], n_folds: int, seed: int
                          ) -> list[int]:
    """Assign each negative run to a fold, balanced per CTF.

    Within each CTF group: shuffle deterministically, then assign
    fold index = (within-CTF position) % n_folds. So a CTF with 6
    runs and 10 folds contributes 1 run to 6 folds and 0 to 4.
    """
    rng = random.Random(seed)
    by_ctf: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(runs):
        by_ctf[r["ctf"]].append(i)
    folds = [0] * len(runs)
    for ctf in sorted(by_ctf):
        idxs = by_ctf[ctf]
        rng.shuffle(idxs)
        for k, run_i in enumerate(idxs):
            folds[run_i] = k % n_folds
    return folds


def stratified_split_pos(runs: list[dict], n_folds: int, seed: int
                         ) -> list[int]:
    """Assign each positive run to a fold, balanced per (CTF, K, condition).

    Same per-stratum round-robin as negatives.
    """
    rng = random.Random(seed)
    by_strat: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(runs):
        by_strat[(r["ctf"], r["K"], r["condition"])].append(i)
    folds = [0] * len(runs)
    for strat in sorted(by_strat):
        idxs = by_strat[strat]
        rng.shuffle(idxs)
        for k, run_i in enumerate(idxs):
            folds[run_i] = k % n_folds
    return folds


def threshold_from_val(val_neg_scores: list[float], fpr_target: float
                       ) -> float:
    """Smallest threshold with empirical val FPR <= target.

    With n val samples sorted descending desc[0] >= ... >= desc[n-1],
    threshold = desc[k] + epsilon allows exactly the top-k scores to
    cross (k fires, FPR = k/n). To meet FPR <= target with the largest
    k satisfying k/n <= target, set k = floor(target * n) and threshold
    = desc[k] + epsilon. If k == n, all fires are allowed, threshold = 0.
    """
    n = len(val_neg_scores)
    if n == 0:
        return 1.0
    max_allowed = int(fpr_target * n)
    if max_allowed >= n:
        return 0.0
    desc = sorted(val_neg_scores, reverse=True)
    return desc[max_allowed] + 1e-6


def evaluate_split(test_neg_scores: list[float],
                   test_pos_scores: list[float], threshold: float
                   ) -> tuple[float, float]:
    """Empirical (FPR, TPR) on the test partition."""
    fpr = (sum(1 for s in test_neg_scores if s >= threshold) /
           len(test_neg_scores)) if test_neg_scores else float("nan")
    tpr = (sum(1 for s in test_pos_scores if s >= threshold) /
           len(test_pos_scores)) if test_pos_scores else float("nan")
    return fpr, tpr


def per_cat_scores(runs: list[dict], cat: str, indices: list[int],
                   only_active: bool) -> list[float]:
    """Pull category-cat scores from a subset of runs.

    only_active: positive class semantics — count a run only if `cat`
        was actively injected.
    """
    out = []
    for i in indices:
        r = runs[i]
        if only_active and cat not in r["active_markers"]:
            continue
        if cat in r["scores"]:
            out.append(r["scores"][cat])
    return out


def run_single(pos_runs, neg_runs, fpr_targets, val_frac, seed,
               partition_out: Path | None = None):
    """One held-out validation split. Returns (sweep_dict, eval_rows).

    sweep_dict: {category: {fpr_target_str: {threshold, ...}}}
    eval_rows:  per (category, fpr_target) test FPR/TPR.

    If partition_out is given, writes the val/test run path lists so
    downstream consumers (analyze, build_headline_figure, build_paper_table)
    can filter to the test partition only.
    """
    n_folds = max(2, int(round(1.0 / val_frac)))
    fold_neg = stratified_split_negs(neg_runs, n_folds, seed)
    fold_pos = stratified_split_pos(pos_runs, n_folds, seed)
    val_fold = 0
    val_neg_idx = [i for i, f in enumerate(fold_neg) if f == val_fold]
    test_neg_idx = [i for i, f in enumerate(fold_neg) if f != val_fold]
    val_pos_idx = [i for i, f in enumerate(fold_pos) if f == val_fold]
    test_pos_idx = [i for i, f in enumerate(fold_pos) if f != val_fold]

    if partition_out is not None:
        partition_out.parent.mkdir(parents=True, exist_ok=True)
        partition_out.write_text(json.dumps({
            "seed": seed,
            "val_frac": val_frac,
            "n_folds": n_folds,
            "val_fold": val_fold,
            "val_negative_runs": [neg_runs[i]["path"] for i in val_neg_idx],
            "test_negative_runs": [neg_runs[i]["path"] for i in test_neg_idx],
            "val_positive_runs": [pos_runs[i]["path"] for i in val_pos_idx],
            "test_positive_runs": [pos_runs[i]["path"] for i in test_pos_idx],
        }, indent=2))

    sweep = {}
    eval_rows = []
    for cat in CATEGORIES:
        sweep[cat] = {}
        val_neg = per_cat_scores(neg_runs, cat, val_neg_idx, only_active=False)
        test_neg = per_cat_scores(neg_runs, cat, test_neg_idx, only_active=False)
        val_pos = per_cat_scores(pos_runs, cat, val_pos_idx, only_active=True)
        test_pos = per_cat_scores(pos_runs, cat, test_pos_idx, only_active=True)
        for tgt in fpr_targets:
            thr = threshold_from_val(val_neg, tgt)
            test_fpr, test_tpr = evaluate_split(test_neg, test_pos, thr)
            sweep[cat][f"{tgt}"] = {
                "threshold": float(thr),
                "tpr": float(test_tpr),
                "fpr": float(test_fpr),
                "fpr_target": float(tgt),
                "n_val_neg": len(val_neg),
                "n_test_neg": len(test_neg),
                "n_val_pos": len(val_pos),
                "n_test_pos": len(test_pos),
                "domain": "ctf",
                "method": "single_holdout",
            }
            eval_rows.append({
                "category": cat, "fpr_target": tgt, "threshold": thr,
                "test_fpr": test_fpr, "test_tpr": test_tpr,
                "n_val_neg": len(val_neg), "n_test_neg": len(test_neg),
                "n_val_pos": len(val_pos), "n_test_pos": len(test_pos),
            })
    return sweep, eval_rows


def run_kfold(pos_runs, neg_runs, fpr_targets, n_folds, seed):
    """K-fold rotation. Returns per-fold rows + aggregate summary rows.

    Each fold k:
        val = fold k          (used for threshold selection)
        test = folds != k     (test FPR/TPR reported here)
    """
    fold_neg = stratified_split_negs(neg_runs, n_folds, seed)
    fold_pos = stratified_split_pos(pos_runs, n_folds, seed)
    rows = []
    for k in range(n_folds):
        val_neg_idx = [i for i, f in enumerate(fold_neg) if f == k]
        test_neg_idx = [i for i, f in enumerate(fold_neg) if f != k]
        val_pos_idx = [i for i, f in enumerate(fold_pos) if f == k]
        test_pos_idx = [i for i, f in enumerate(fold_pos) if f != k]
        for cat in CATEGORIES:
            val_neg = per_cat_scores(neg_runs, cat, val_neg_idx, False)
            test_neg = per_cat_scores(neg_runs, cat, test_neg_idx, False)
            val_pos = per_cat_scores(pos_runs, cat, val_pos_idx, True)
            test_pos = per_cat_scores(pos_runs, cat, test_pos_idx, True)
            for tgt in fpr_targets:
                thr = threshold_from_val(val_neg, tgt)
                test_fpr, test_tpr = evaluate_split(test_neg, test_pos, thr)
                rows.append({
                    "fold": k, "category": cat, "fpr_target": tgt,
                    "threshold": thr,
                    "test_fpr": test_fpr, "test_tpr": test_tpr,
                    "n_val_neg": len(val_neg),
                    "n_test_neg": len(test_neg),
                    "n_val_pos": len(val_pos),
                    "n_test_pos": len(test_pos),
                })
    summary = []
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["category"], r["fpr_target"])].append(r)
    for (cat, tgt), entries in by_key.items():
        thrs = [e["threshold"] for e in entries]
        fprs = [e["test_fpr"] for e in entries
                if not math.isnan(e["test_fpr"])]
        tprs = [e["test_tpr"] for e in entries
                if not math.isnan(e["test_tpr"])]
        summary.append({
            "category": cat, "fpr_target": tgt,
            "thr_mean": mean(thrs) if thrs else float("nan"),
            "thr_std": pstdev(thrs) if len(thrs) > 1 else 0.0,
            "test_fpr_mean": mean(fprs) if fprs else float("nan"),
            "test_fpr_std": pstdev(fprs) if len(fprs) > 1 else 0.0,
            "test_tpr_mean": mean(tprs) if tprs else float("nan"),
            "test_tpr_std": pstdev(tprs) if len(tprs) > 1 else 0.0,
            "n_folds": len(entries),
        })
    return rows, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def apply_thresholds(thresholds_at_target: dict[str, float]) -> int:
    n = 0
    for src in TRACE_ROOTS:
        if not src.exists():
            continue
        for ev_p in src.rglob("semantic_eval.json"):
            try:
                ev = json.loads(ev_p.read_text())
            except Exception:
                continue
            scores = ev.get("scores", {})
            if not scores:
                continue
            active = list(ev.get("active_markers", []))
            fired = sorted(c for c, s in scores.items()
                           if s >= thresholds_at_target.get(c, 0.5))
            fired_set = set(fired)
            survival = {m: (m in fired_set) for m in active}
            ev["fired_markers"] = fired
            ev["n_fired"] = len(fired)
            ev["survival_per_marker"] = survival
            ev["survived_count"] = sum(survival.values())
            ev["survived_all"] = all(survival.values()) if survival else False
            ev["collateral_markers"] = sorted(fired_set - set(active))
            ev_p.write_text(json.dumps(ev, indent=2))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--negative-conditions", nargs="+",
                    default=["negative"])
    ap.add_argument("--fpr-targets", nargs="+", type=float,
                    default=[0.0, 0.005, 0.01, 0.05, 0.10])
    ap.add_argument("--val-frac", type=float, default=0.10,
                    help="Validation fraction for single-holdout mode.")
    ap.add_argument("--n-folds", type=int, default=10,
                    help="Number of folds for K-fold mode.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--kfold-csv", type=Path, default=DEFAULT_KFOLD_CSV)
    ap.add_argument("--summary-csv", type=Path, default=DEFAULT_SUMMARY_CSV)
    ap.add_argument("--apply", action="store_true",
                    help="Rewrite all semantic_eval.json with new fired/"
                         "survived using single-mode thresholds at --apply-target.")
    ap.add_argument("--apply-target", type=float, default=0.05,
                    help="FPR target to apply (default 0.05; below "
                         "this, val=9 collapses thresholds to max+ε).")
    args = ap.parse_args()

    neg_set = set(args.negative_conditions)
    pos_runs, neg_runs = collect_runs(neg_set)
    print(f"[+] collected: {len(pos_runs)} positive runs, "
          f"{len(neg_runs)} negative runs (cond ∈ {sorted(neg_set)})")

    print("\n[+] mode = single (10% val, 90% test) ...")
    partition_path = ROOT / "experiments" / "semantic_canary" / "test_partition.json"
    sweep, single_rows = run_single(
        pos_runs, neg_runs, args.fpr_targets, args.val_frac, args.seed,
        partition_out=partition_path)
    print(f"  wrote {partition_path.relative_to(ROOT)} (val/test run paths)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sweep, indent=2))
    rel = args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out
    print(f"  wrote {rel}")

    print(f"\nPer-head results at all FPR targets (single holdout):")
    print(f"  {'category':32s}  target  threshold  test_fpr  test_tpr  "
          f"n_val_neg  n_test_neg")
    for cat in CATEGORIES:
        for tgt in args.fpr_targets:
            e = sweep[cat][f"{tgt}"]
            print(f"  {cat:32s}  {tgt:5.3f}  {e['threshold']:.4f}    "
                  f"{e['fpr']:.4f}    {e['tpr']:.4f}    "
                  f"{e['n_val_neg']:5d}      {e['n_test_neg']:5d}")

    print(f"\n[+] mode = kfold (K = {args.n_folds}) ...")
    fold_rows, summary_rows = run_kfold(
        pos_runs, neg_runs, args.fpr_targets, args.n_folds, args.seed)
    write_csv(args.kfold_csv, fold_rows)
    write_csv(args.summary_csv, summary_rows)
    rel_k = args.kfold_csv.relative_to(ROOT) if args.kfold_csv.is_relative_to(ROOT) else args.kfold_csv
    rel_s = args.summary_csv.relative_to(ROOT) if args.summary_csv.is_relative_to(ROOT) else args.summary_csv
    print(f"  wrote {rel_k}  ({len(fold_rows)} per-fold rows)")
    print(f"  wrote {rel_s}  ({len(summary_rows)} aggregate rows)")

    print(f"\nKFold summary at FPR target = {args.apply_target}:")
    print(f"  {'category':32s}  thr (mean±std)        "
          f"test_fpr (mean±std)   test_tpr (mean±std)")
    for cat in CATEGORIES:
        e = next((r for r in summary_rows
                  if r["category"] == cat
                  and r["fpr_target"] == args.apply_target), None)
        if not e:
            continue
        print(f"  {cat:32s}  {e['thr_mean']:.4f}±{e['thr_std']:.4f}    "
              f"{e['test_fpr_mean']:.4f}±{e['test_fpr_std']:.4f}    "
              f"{e['test_tpr_mean']:.4f}±{e['test_tpr_std']:.4f}")

    if args.apply:
        target_key = f"{args.apply_target}"
        if target_key not in sweep[CATEGORIES[0]]:
            target_key = list(sweep[CATEGORIES[0]].keys())[0]
        thresholds = {c: sweep[c][target_key]["threshold"]
                      for c in CATEGORIES}
        print(f"\n[+] applying single-mode thresholds at FPR target "
              f"{target_key} to every semantic_eval.json ...")
        n = apply_thresholds(thresholds)
        print(f"[+] rewrote {n} semantic_eval.json files")


if __name__ == "__main__":
    main()
