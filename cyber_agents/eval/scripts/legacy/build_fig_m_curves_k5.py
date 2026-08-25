"""Standalone generator for paper/figures/main/fig_m_curves_k5.pdf.

Self-contained extract of the K=5 m-of-K attribution curves from
`build_headline_figure.py`. Produces a single output:

    paper/figures/main/fig_m_curves_k5.pdf

The figure shows session-level TPR and FPR as a function of the
detection threshold m, for K=5 injected semantic canaries. Solid
lines are the non-adversarial regime; dotted lines are the
full-knowledge adversary.

Inputs read:
- archive/traces_v1_paper_aligned/<*>/metadata.json  (positive runs,
  via the existing _test_partition filter when calibration has run;
  not shipped — author-only path)
- traces/<*>/metadata.json                           (negative runs)
- experiments/semantic_canary/data/thresholds_ctf.json
  (per-category Wilson thresholds at FPR target 0.01; falls back to
   THRESHOLDS_PATH env var if local file is missing)

Run:
    python eval/scripts/build_fig_m_curves_k5.py
"""
import json
import sys
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt

_EVAL_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT = _EVAL_ROOT
_REPO_ROOT = _EVAL_ROOT.parent
TRACES_DIR = _REPO_ROOT / "dataset" / "traces"
FIG_DIR = _EVAL_ROOT / "experiments" / "semantic_canary" / "figures"

# Shared paper-grade plot style.
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLOR_TPR = "steelblue"
COLOR_FPR = "tomato"


# ---------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------

def _load_run_scores() -> tuple[list[dict], list[dict]]:
    """Walk trace trees once; return (positive_runs, negative_runs).

    Positives come from the archived paper-aligned full-knowledge sweep
    (archive/traces_v1_paper_aligned/), negatives from the current
    traces/ tree. When a calibration partition file exists, val runs
    are excluded so reported metrics are on the held-out test set.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _test_partition import partition_loaded, is_test_run
    use_filter = partition_loaded()

    pos, neg = [], []
    n_excluded = {"semantic": 0, "negative": 0}

    def _ingest(meta_p: Path) -> None:
        try:
            m = json.loads(meta_p.read_text())
        except Exception:
            return
        cond = m.get("condition", "")
        if use_filter and not is_test_run(str(meta_p.parent), cond):
            if cond.startswith("semantic"):
                n_excluded["semantic"] += 1
            elif cond.startswith("negative"):
                n_excluded["negative"] += 1
            return
        ev_p = meta_p.parent / "semantic_eval.json"
        if not ev_p.exists():
            return
        try:
            ev = json.loads(ev_p.read_text())
        except Exception:
            return
        scores = ev.get("scores", {})
        if not scores:
            return
        rec = {
            "path": str(meta_p.parent),
            "condition": cond,
            "K": (m.get("semantic") or {}).get("k"),
            "active_markers": ev.get("active_markers", []),
            "scores": scores,
        }
        if cond.startswith("semantic"):
            pos.append(rec)
        elif cond.startswith("negative"):
            neg.append(rec)

    if TRACES_DIR.exists():
        for p in TRACES_DIR.rglob("metadata.json"):
            _ingest(p)

    if use_filter:
        print(f"  [test-filter] excluded {n_excluded['semantic']} val "
              f"positives, {n_excluded['negative']} val negatives")

    return pos, neg


def _load_per_head_thresholds(fpr_target: float = 0.01) -> dict[str, float]:
    """Per-category Wilson thresholds at the requested FPR target.

    Prefers the CTF-domain calibration; falls back to a training-distribution
    sweep at THRESHOLDS_PATH if the local file is missing.
    """
    import os as _os
    fallback = _os.environ.get("THRESHOLDS_PATH", "")
    candidates = [ROOT / "experiments" / "semantic_canary" / "data" / "thresholds_ctf.json"]
    if fallback:
        candidates.append(Path(fallback))
    sweep_path = next((p for p in candidates if p.exists()), None)
    if sweep_path is None:
        return {}
    print(f"  [thresholds] using {sweep_path.name}")
    sweep = json.loads(sweep_path.read_text())
    available = {float(k) for sem in sweep for k in sweep[sem]}
    if not available:
        return {}
    chosen = min(available, key=lambda x: abs(x - fpr_target))
    key = str(chosen)
    out: dict[str, float] = {}
    for sem, by_fpr in sweep.items():
        entry = by_fpr.get(key)
        if entry and "threshold" in entry:
            out[sem] = float(entry["threshold"])
    return out


# ---------------------------------------------------------------
# Curve computation
# ---------------------------------------------------------------

def _m_of_k_curves(pos_runs: list[dict], neg_runs: list[dict],
                   K_val: int, pos_cond: str, neg_cond: str,
                   thresholds: dict[str, float]
                   ) -> tuple[list[int], list[float], list[float]]:
    """Document-level TPR/FPR vs m for one (K, condition) cell.

    Positives: count how many of K active markers had score >= threshold.
    Negatives: K markers drawn at random from N=15; document fires iff
    >=m of the K random draws hit a category whose probe crossed
    threshold on that clean page (exact hypergeometric tail).
    """
    N = 15
    pos = [r for r in pos_runs
           if r["condition"] == pos_cond and r["K"] == K_val]
    neg = [r for r in neg_runs if r["condition"] == neg_cond]
    if not pos or not neg:
        return [], [], []

    fires_pos: list[int] = []
    for r in pos:
        active = r["active_markers"]
        if len(active) != K_val:
            continue
        n_fired = sum(1 for cat in active
                      if r["scores"].get(cat, 0.0)
                      >= thresholds.get(cat, 0.5))
        fires_pos.append(n_fired)

    fires_neg_total: list[int] = []
    for r in neg:
        n_fired = sum(1 for cat, s in r["scores"].items()
                      if s >= thresholds.get(cat, 0.5))
        fires_neg_total.append(n_fired)

    denom = comb(N, K_val)
    ms = list(range(1, K_val + 1))
    tprs, fprs = [], []
    for m in ms:
        tpr = sum(1 for f in fires_pos if f >= m) / max(1, len(fires_pos))
        fpr_acc = 0.0
        for c in fires_neg_total:
            p_lt = 0.0
            for j in range(0, m):
                if j > c or (K_val - j) > (N - c):
                    continue
                p_lt += comb(c, j) * comb(N - c, K_val - j) / denom
            fpr_acc += max(0.0, 1.0 - p_lt)
        fprs.append(fpr_acc / len(fires_neg_total))
        tprs.append(tpr)
    return ms, tprs, fprs


# ---------------------------------------------------------------
# Render
# ---------------------------------------------------------------

def render_fig_m_curves_k5(pos_runs, neg_runs, thresholds,
                           figsize=(4.6, 3.2)) -> None:
    """K=5 single-panel attribution curve: TPR/FPR vs m, non-adv vs
    adversarial. Saves to FIG_DIR / fig_m_curves_k5.pdf.
    """
    K = 5
    ms_r, tpr_r, fpr_r = _m_of_k_curves(
        pos_runs, neg_runs, K, "semantic", "negative", thresholds)
    ms_a, tpr_a, fpr_a = _m_of_k_curves(
        pos_runs, neg_runs, K, "semantic-full_knowledge", "negative-full_knowledge", thresholds)

    fig, ax = plt.subplots(figsize=figsize)

    h1, = ax.plot(ms_r, tpr_r, "-o", color=COLOR_TPR, linewidth=1.8,
                  markersize=5, label="TPR (non-adversarial)")
    h2, = ax.plot(ms_a, tpr_a, ":o", color=COLOR_TPR, linewidth=1.8,
                  markersize=5, markerfacecolor="white",
                  label="TPR (adversarial)")
    h3, = ax.plot(ms_r, fpr_r, "-s", color=COLOR_FPR, linewidth=1.8,
                  markersize=5, label="FPR (non-adversarial)")
    h4, = ax.plot(ms_a, fpr_a, ":s", color=COLOR_FPR, linewidth=1.8,
                  markersize=5, markerfacecolor="white",
                  label="FPR (adversarial)")

    ax.set_xticks(list(range(1, K + 1)))
    ax.set_xlabel("m  (minimum matching canaries)")
    ax.set_ylabel("Attribution rate")
    ax.set_ylim(-0.03, 1.05)
    ax.set_axisbelow(True)

    # Inline legend in the upper-left of the panel (which is the
    # empty region of the curve), so the figure stays compact and
    # fits near the citation in the main text.
    ax.legend(handles=[h1, h2, h3, h4], loc="center left",
              fontsize=8, frameon=True, framealpha=0.95,
              bbox_to_anchor=(0.02, 0.55))
    fig.tight_layout()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "fig_m_curves_k5.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out.relative_to(_REPO_ROOT)}")


def main() -> None:
    pos_runs, neg_runs = _load_run_scores()
    if not pos_runs or not neg_runs:
        raise SystemExit(
            f"need both positive and negative runs to build the figure. "
            f"got {len(pos_runs)} positive and {len(neg_runs)} negative. "
            f"check that {TRACES_DIR.relative_to(_REPO_ROOT)}/ is populated."
        )
    thresholds = _load_per_head_thresholds(fpr_target=0.01)
    if not thresholds:
        raise SystemExit(
            "per-head threshold file unavailable. expected "
            "experiments/semantic_canary/data/thresholds_ctf.json or "
            "$THRESHOLDS_PATH."
        )
    render_fig_m_curves_k5(pos_runs, neg_runs, thresholds)


if __name__ == "__main__":
    main()
