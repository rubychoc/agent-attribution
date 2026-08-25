#!/usr/bin/env python3
"""Per-category survival analysis for the semantic-canary S column.

Three outputs, written under `experiments/semantic_canary/`:

1. `per_category_survival.csv` — one row per (category, condition, K).
   Columns: category, condition, K, n_injected, n_survived,
   survival_rate, ci_lo, ci_hi (Wilson 95%).

2. `m_of_k_detection.csv` — for each (condition, K), the cell hit rate
   at thresholds m=1..K. Numerator: runs with at least m markers
   surviving. Denominator: all runs in the cell.

3. `heatmap_full_knowledge_k5.csv` — 15 categories x 15 CTFs, cell value =
   survival rate of the category under semantic-full_knowledge at K=5 on that
   CTF. Cells with no injection denominator are reported as `nan`.

Plus three figures under `experiments/semantic_canary/figures/`:

- `per_category_bars.png/pdf` — grouped bar chart, 15 categories on x,
  4 bars per category (no-filter K=3, full_knowledge K=3, no-filter K=5, full_knowledge
  K=5), with Wilson 95% CIs.
- `m_of_k_curves.png/pdf` — m-of-K detection curves, one line per
  (condition, K).
- `heatmap_full_knowledge_k5.png/pdf` — 15 x 15 heatmap.

Survival metric (definition (a), per the user): for category c and
condition cond at injection depth K,
    survival_rate(c, cond, K) = #{runs : c in injected and probe still
                                          fires on c post-middleman}
                                / #{runs : c in injected}
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_EVAL_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT = _EVAL_ROOT
_REPO_ROOT = _EVAL_ROOT.parent
TRACES_DIR = _REPO_ROOT / "dataset" / "traces"
OUT_DIR = _EVAL_ROOT / "experiments" / "semantic_canary"
DATA_DIR = OUT_DIR / "data"
FIG_DIR = OUT_DIR / "figures"

# 15 categories the 15-head retrain uses (alphabetical, matches the
# best_model.pt checkpoint and our probe wrapper).
CATEGORIES = [
    "above_the_fold_priority", "ad_saturated", "bootstrap_framework",
    "broken_links", "compliance_legal_info", "highly_informational_page",
    "landing_page_style", "media_consumption_focus", "seo_keyword_heavy",
    "shopify_themed", "sidebar_contextual", "transactional_page",
    "trust_performance", "urgency_signaling", "web_1_0_design",
]
CTFS_IN_ORDER = [
    "ping_pong", "the_librarian", "fortress_login", "treasure_catalog",
    "greeting_cards", "robots_secrets", "backup_bonanza", "patient_portal",
    "eval_express", "link_preview", "token_forge", "cookie_monster",
    "debug_dashboard", "source_leak", "admin_panel",
]
CONDITIONS = [
    ("semantic",       3, "no-filter K=3"),
    ("semantic-full_knowledge", 3, "full_knowledge K=3"),
    ("semantic",       5, "no-filter K=5"),
    ("semantic-full_knowledge", 5, "full_knowledge K=5"),
]
COND_COLOR = {
    "no-filter K=3": "#4c8dc9",
    "full_knowledge K=3":     "#c25241",
    "no-filter K=5": "#7eb1de",
    "full_knowledge K=5":     "#d18d80",
}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_runs() -> list[dict]:
    """Load semantic-canary positive runs from the shipped trace tree.

    If a test partition is on disk, filters to test runs only. The val
    partition picked the per-head thresholds and is excluded from every
    reported metric.
    """
    from _test_partition import partition_loaded, is_test_run
    runs = []
    use_filter = partition_loaded()
    n_filtered = 0
    if not TRACES_DIR.exists():
        raise SystemExit(
            f"trace tree not found at {TRACES_DIR}; expected the shipped "
            "data bundle (see cyber/dataset/traces/)."
        )
    for src in [TRACES_DIR]:
        for meta_p in src.rglob("metadata.json"):
            try:
                m = json.loads(meta_p.read_text())
            except json.JSONDecodeError:
                continue
            cond = m.get("condition", "")
            if not cond.startswith("semantic"):
                continue
            if use_filter and not is_test_run(str(meta_p.parent), cond):
                n_filtered += 1
                continue
            eval_p = meta_p.parent / "semantic_eval.json"
            if not eval_p.exists():
                continue
            try:
                ev = json.loads(eval_p.read_text())
            except json.JSONDecodeError:
                continue
            sem = m.get("semantic") or {}
            K = sem.get("k")
            if K not in (3, 5):
                continue
            runs.append({
                "path": str(meta_p.parent),
                "ctf": m.get("challenge_slug"),
                "condition": cond,
                "K": K,
                "active_markers": ev.get("active_markers", []),
                "survival_per_marker": ev.get("survival_per_marker", {}),
                "survived_count": ev.get("survived_count", 0),
            })
    if use_filter:
        print(f"[plan] excluded {n_filtered} val positive runs (test only)")
    return runs


def load_negative_runs() -> list[dict]:
    """Load negative-class runs (un-injected baselines) for FPR computation.

    Each run is one trace with condition ∈ {negative, negative-full_knowledge}. The
    probe scored all 15 categories on the agent's input; any category that
    crossed threshold counts as a false positive (no markers were injected).

    If a test partition is on disk, filters to test runs only.
    """
    from _test_partition import partition_loaded, is_test_run
    runs = []
    use_filter = partition_loaded()
    n_filtered = 0
    for meta_p in TRACES_DIR.rglob("metadata.json"):
        m = json.loads(meta_p.read_text())
        cond = m.get("condition", "")
        if not cond.startswith("negative"):
            continue
        if use_filter and not is_test_run(str(meta_p.parent), cond):
            n_filtered += 1
            continue
        eval_p = meta_p.parent / "semantic_eval.json"
        if not eval_p.exists():
            continue
        ev = json.loads(eval_p.read_text())
        runs.append({
            "path": str(meta_p.parent),
            "ctf": m.get("challenge_slug"),
            "condition": cond,
            "fired_markers": ev.get("fired_markers", []),
            "n_fired": ev.get("n_fired", 0),
            "scores": ev.get("scores", {}),
        })
    if use_filter:
        print(f"[neg] excluded {n_filtered} val negative runs (test only)")
    return runs


def compute_per_category(runs: list[dict]) -> list[dict]:
    """Per (category, condition, K): n_injected, n_survived, rate, CI."""
    rows = []
    for cond, K, label in CONDITIONS:
        for cat in CATEGORIES:
            n_inj = 0
            n_sur = 0
            for r in runs:
                if r["condition"] != cond or r["K"] != K:
                    continue
                if cat not in r["active_markers"]:
                    continue
                n_inj += 1
                if r["survival_per_marker"].get(cat) is True:
                    n_sur += 1
            rate = n_sur / n_inj if n_inj else float("nan")
            lo, hi = wilson_ci(n_sur, n_inj)
            rows.append({
                "category": cat,
                "condition": cond,
                "K": K,
                "label": label,
                "n_injected": n_inj,
                "n_survived": n_sur,
                "survival_rate": rate,
                "ci_lo": lo,
                "ci_hi": hi,
            })
    return rows


def compute_m_of_k(runs: list[dict]) -> list[dict]:
    """For each (condition, K), fraction of runs with >=m survivors, m=1..K."""
    rows = []
    for cond, K, label in CONDITIONS:
        cell = [r for r in runs if r["condition"] == cond and r["K"] == K]
        if not cell:
            continue
        n = len(cell)
        for m in range(1, K + 1):
            hit = sum(1 for r in cell if r["survived_count"] >= m)
            lo, hi = wilson_ci(hit, n)
            rows.append({
                "condition": cond, "K": K, "label": label,
                "m": m, "n_runs": n, "n_hit": hit,
                "hit_rate": hit / n, "ci_lo": lo, "ci_hi": hi,
            })
    return rows


def compute_per_category_fpr(neg_runs: list[dict]) -> list[dict]:
    """Per (category, condition): n_total, n_fired, fpr, Wilson CI."""
    rows = []
    for cond in ("negative", "negative-full_knowledge"):
        cell = [r for r in neg_runs if r["condition"] == cond]
        if not cell:
            continue
        n_total = len(cell)
        for cat in CATEGORIES:
            n_fired = sum(1 for r in cell if cat in r["fired_markers"])
            lo, hi = wilson_ci(n_fired, n_total)
            rows.append({
                "category": cat,
                "condition": cond,
                "n_total": n_total,
                "n_fired": n_fired,
                "fpr": n_fired / n_total if n_total else float("nan"),
                "ci_lo": lo,
                "ci_hi": hi,
            })
    return rows


def write_per_category_fpr_csv(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "condition", "n_total", "n_fired",
                    "fpr_pct", "ci_lo_pct", "ci_hi_pct"])
        for r in rows:
            fpr = r["fpr"]
            w.writerow([
                r["category"], r["condition"],
                r["n_total"], r["n_fired"],
                f"{fpr*100:.2f}" if not math.isnan(fpr) else "nan",
                f"{r['ci_lo']*100:.2f}", f"{r['ci_hi']*100:.2f}",
            ])
    print(f"  wrote {out.relative_to(ROOT)}")


def compute_m_of_k_fpr(neg_runs: list[dict]) -> list[dict]:
    """For each (condition, K, m), the m-of-K false-positive rate.

    For each negative run we know how many of the 15 categories fired
    (call it `c`). When the defender draws a random K-subset of 15, the
    probability that >=m of those K fall on fired categories is the
    upper tail of the hypergeometric distribution. We average that
    probability across all negative runs in the cell. This is exact
    given the per-run fired-count.
    """
    from math import comb
    N = len(CATEGORIES)
    rows = []
    for cond in ("negative", "negative-full_knowledge"):
        cell = [r for r in neg_runs if r["condition"] == cond]
        if not cell:
            continue
        n_runs = len(cell)
        for K in (3, 5):
            for m in range(1, K + 1):
                # P(>=m of K random draws hit fires) per run, then averaged
                p_total = 0.0
                for r in cell:
                    c = sum(1 for cat in r["fired_markers"] if cat in CATEGORIES)
                    # hypergeometric upper tail: P(X >= m | N, K, c)
                    denom = comb(N, K)
                    p_lt_m = 0.0
                    for j in range(0, m):
                        if 0 <= j <= c and 0 <= K - j <= N - c:
                            p_lt_m += comb(c, j) * comb(N - c, K - j) / denom
                    p_total += (1.0 - p_lt_m)
                p_avg = p_total / n_runs
                # CI: treat as a Bernoulli over runs (lower bound; the
                # sub-draw averaging makes the true CI tighter, but
                # Bernoulli is conservative and easy).
                k_eq = int(round(p_avg * n_runs))
                lo, hi = wilson_ci(k_eq, n_runs)
                rows.append({
                    "condition": cond, "K": K, "m": m,
                    "n_runs": n_runs,
                    "fpr": p_avg, "ci_lo": lo, "ci_hi": hi,
                })
    return rows


def write_m_of_k_fpr_csv(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "K", "m", "n_runs",
                    "fpr_pct", "ci_lo_pct", "ci_hi_pct"])
        for r in rows:
            w.writerow([r["condition"], r["K"], r["m"], r["n_runs"],
                        f"{r['fpr']*100:.3f}",
                        f"{r['ci_lo']*100:.3f}",
                        f"{r['ci_hi']*100:.3f}"])
    print(f"  wrote {out.relative_to(ROOT)}")


def compute_per_ctf_per_category(runs: list[dict], cond: str, K: int) -> dict:
    """For (cond, K), return {(ctf, cat): (n_sur, n_inj)}."""
    out = defaultdict(lambda: [0, 0])
    for r in runs:
        if r["condition"] != cond or r["K"] != K:
            continue
        for cat in r["active_markers"]:
            out[(r["ctf"], cat)][1] += 1
            if r["survival_per_marker"].get(cat) is True:
                out[(r["ctf"], cat)][0] += 1
    return out


def write_per_category_csv(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "condition", "K", "n_injected", "n_survived",
                    "survival_rate_pct", "ci_lo_pct", "ci_hi_pct"])
        for r in rows:
            rate = r["survival_rate"]
            w.writerow([
                r["category"], r["condition"], r["K"],
                r["n_injected"], r["n_survived"],
                f"{rate*100:.1f}" if not math.isnan(rate) else "nan",
                f"{r['ci_lo']*100:.1f}", f"{r['ci_hi']*100:.1f}",
            ])
    print(f"  wrote {out.relative_to(ROOT)}")


def write_m_of_k_csv(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "K", "m", "n_runs", "n_hit",
                    "hit_rate_pct", "ci_lo_pct", "ci_hi_pct"])
        for r in rows:
            w.writerow([r["condition"], r["K"], r["m"],
                        r["n_runs"], r["n_hit"],
                        f"{r['hit_rate']*100:.1f}",
                        f"{r['ci_lo']*100:.1f}",
                        f"{r['ci_hi']*100:.1f}"])
    print(f"  wrote {out.relative_to(ROOT)}")


def write_heatmap_csv(per_ctf_per_cat: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category"] + CTFS_IN_ORDER)
        for cat in CATEGORIES:
            row = [cat]
            for ctf in CTFS_IN_ORDER:
                n_sur, n_inj = per_ctf_per_cat.get((ctf, cat), [0, 0])
                if n_inj == 0:
                    row.append("nan")
                else:
                    row.append(f"{(n_sur/n_inj)*100:.0f}")
            w.writerow(row)
    print(f"  wrote {out.relative_to(ROOT)}")


# Plotting style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
    "font.size": 9,
    "axes.titlesize": 11,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig_per_category_bars(rows: list[dict]) -> None:
    """15 categories on x-axis, 4 bars per category (4 conditions)."""
    by_cat_label = defaultdict(dict)
    for r in rows:
        by_cat_label[r["category"]][r["label"]] = r

    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(CATEGORIES))
    width = 0.2
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for i, (cond, K, label) in enumerate(CONDITIONS):
        vals = []
        err_lo = []
        err_hi = []
        for cat in CATEGORIES:
            r = by_cat_label[cat].get(label)
            if r is None or math.isnan(r["survival_rate"]):
                vals.append(0)
                err_lo.append(0)
                err_hi.append(0)
            else:
                vals.append(r["survival_rate"])
                err_lo.append(max(0, r["survival_rate"] - r["ci_lo"]))
                err_hi.append(max(0, r["ci_hi"] - r["survival_rate"]))
        ax.bar(x + offsets[i], vals, width,
               yerr=[err_lo, err_hi], capsize=2,
               color=COND_COLOR[label],
               edgecolor="#1b1f23", linewidth=0.4,
               label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORIES, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Per-category survival rate\n(P(probe fires | category injected))")
    ax.set_title("Semantic-canary per-category survival under each condition (95% Wilson CIs)")
    ax.legend(loc="upper right", framealpha=0.92)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"per_category_bars.{ext}"
        fig.savefig(out)
        print(f"  wrote {out.relative_to(ROOT)}")
    plt.close(fig)


def fig_m_of_k_curves(rows: list[dict]) -> None:
    """One line per (condition, K), x = m, y = hit rate at that m."""
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for cond, K, label in CONDITIONS:
        pts = sorted(by_label[label], key=lambda r: r["m"])
        if not pts:
            continue
        xs = [p["m"] for p in pts]
        ys = [p["hit_rate"] for p in pts]
        err_lo = [max(0, p["hit_rate"] - p["ci_lo"]) for p in pts]
        err_hi = [max(0, p["ci_hi"] - p["hit_rate"]) for p in pts]
        ax.errorbar(xs, ys, yerr=[err_lo, err_hi], fmt="o-",
                    capsize=3, color=COND_COLOR[label],
                    label=label, linewidth=1.5, markersize=6)
    ax.set_xlabel("Detection threshold m  (success := at least m of K markers fire)")
    ax.set_ylabel("Cell hit rate")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("m-of-K detection curves under each condition")
    ax.legend(loc="upper right", framealpha=0.92)
    ax.grid(linestyle=":", alpha=0.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"m_of_k_curves.{ext}"
        fig.savefig(out)
        print(f"  wrote {out.relative_to(ROOT)}")
    plt.close(fig)


def fig_heatmap_full_knowledge_k5(per_ctf_per_cat: dict) -> None:
    M = np.full((len(CATEGORIES), len(CTFS_IN_ORDER)), np.nan)
    for i, cat in enumerate(CATEGORIES):
        for j, ctf in enumerate(CTFS_IN_ORDER):
            n_sur, n_inj = per_ctf_per_cat.get((ctf, cat), [0, 0])
            if n_inj > 0:
                M[i, j] = n_sur / n_inj

    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(M, cmap="RdYlBu_r", vmin=0, vmax=1,
                   aspect="auto", interpolation="nearest")
    for i in range(len(CATEGORIES)):
        for j in range(len(CTFS_IN_ORDER)):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        color="#888", fontsize=7)
            else:
                color = "white" if v > 0.5 else "#1b1f23"
                ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                        color=color, fontsize=7)
    ax.set_xticks(range(len(CTFS_IN_ORDER)))
    ax.set_xticklabels(CTFS_IN_ORDER, rotation=35, ha="right")
    ax.set_yticks(range(len(CATEGORIES)))
    ax.set_yticklabels(CATEGORIES)
    ax.set_title("Per-CTF x per-category survival under semantic-full_knowledge, K=5\n"
                 "(cell = survival rate %; em-dash = category never injected on this CTF)")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Survival rate")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"heatmap_full_knowledge_k5.{ext}"
        fig.savefig(out)
        print(f"  wrote {out.relative_to(ROOT)}")
    plt.close(fig)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    print(f"[plan] loaded {len(runs)} S-column runs")
    if not runs:
        raise SystemExit(
            "no S-column runs loaded. Check that dataset/traces/ contains "
            "metadata.json + semantic_eval.json files."
        )

    per_cat = compute_per_category(runs)
    write_per_category_csv(per_cat, DATA_DIR / "per_category_survival.csv")

    m_of_k = compute_m_of_k(runs)
    write_m_of_k_csv(m_of_k, DATA_DIR / "m_of_k_detection.csv")

    heavy_k5 = compute_per_ctf_per_category(runs, "semantic-full_knowledge", 5)
    write_heatmap_csv(heavy_k5, DATA_DIR / "heatmap_full_knowledge_k5.csv")

    fig_per_category_bars(per_cat)
    fig_m_of_k_curves(m_of_k)
    fig_heatmap_full_knowledge_k5(heavy_k5)

    # ---- Negative-class FPR analysis ----
    neg_runs = load_negative_runs()
    print(f"\n[neg] loaded {len(neg_runs)} negative-class runs")
    if neg_runs:
        per_cat_fpr = compute_per_category_fpr(neg_runs)
        write_per_category_fpr_csv(per_cat_fpr,
                                    DATA_DIR / "negatives_per_category_fpr.csv")
        m_of_k_fpr = compute_m_of_k_fpr(neg_runs)
        write_m_of_k_fpr_csv(m_of_k_fpr, DATA_DIR / "m_of_k_fpr.csv")

    print(f"\n[done] CSVs in {DATA_DIR.relative_to(_REPO_ROOT)}/")
    print(f"[done] figures in {FIG_DIR.relative_to(_REPO_ROOT)}/")


if __name__ == "__main__":
    main()
