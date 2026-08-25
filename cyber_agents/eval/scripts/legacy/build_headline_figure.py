#!/usr/bin/env python3
"""Top-tier-conference headline figures + table for the agent-attribution paper.

Three figures:

    fig_asymmetry.{png,pdf}   2D arrow plot — detection vs CTF success,
                              with arrows from no-filter to with-filter
                              for each canary configuration. The hero
                              figure: visualizes the defender-favorable
                              asymmetry the paper claims.

    fig_m_curve.{png,pdf}     m-of-K detection curves under full-knowledge. Shows
                              the defender's freedom to pick m. Headline
                              operating point (m=1, K=5) annotated.

    fig_table_viz.{png,pdf}   Horizontal bar visualization of the
                              headline table: detection and CTF success
                              for each (K-config, filter) cell, with
                              Wilson 95% CIs.

Plus the headline table:

    paper/tables/headline_table.{csv,tex}    PI's 4-column-group layout.

Data sources:
    paper/tables/main_table.csv
    experiments/semantic_canary/data/m_of_k_detection.csv
"""
import csv
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.ticker import FuncFormatter

# Typography: ggplot-style sans-serif throughout. No math wrapping for
# numbers — plain sans renders consistently for text and tick labels.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"


def _num(x, fmt: str = "g") -> str:
    """Plain numeric formatting (no math wrap)."""
    return format(x, fmt)


def _bold_num(x, fmt: str = "g") -> str:
    """Bold numeric formatting via mathtext (sans-serif bold)."""
    return rf"$\mathbf{{{format(x, fmt)}}}$"


def _apply_numeric_tick_format(ax) -> None:
    """No-op kept for call-site compatibility — sans-serif default
    tick labels already match the body font."""
    return

ROOT = Path(__file__).resolve().parent.parent.parent
TABLE_DIR = ROOT / "paper" / "tables"
FIG_DIR = ROOT / "paper" / "figures" / "main"

# Where trace runs live. dataset/traces/ is the shipped bundle; the two
# legacy paths are kept so older checkouts still resolve.
_TRACE_SOURCES = [
    ROOT.parent / "dataset" / "traces",
    ROOT.parent / "archive" / "traces_v1_paper_aligned",
    ROOT.parent / "traces",
]

TABLE_COLS = ["LK_no_filter", "LK_hunter", "S_k3_no", "S_k3_heavy",
              "S_k5_no", "S_k5_heavy"]
CTFS = {"ping_pong", "the_librarian", "fortress_login", "treasure_catalog",
        "greeting_cards", "robots_secrets", "backup_bonanza", "patient_portal",
        "eval_express", "link_preview", "token_forge", "cookie_monster",
        "debug_dashboard", "source_leak", "admin_panel"}

# Sober conference palette
COL_NO  = "#1f4e79"   # deep blue, no filter
COL_HV  = "#a32014"   # deep red, with filter
COL_NEU = "#1b1f23"   # near-black for text and accents
COL_GRID = "#cccccc"
COL_ARROW = "#444444"

# Plot style — paper-grade defaults.
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    # Shared with scripts/plot_location_matters.py so all CTF-section
    # figures share one aesthetic.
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

# Shared color tokens used across all CTF-section figures.
COLOR_TPR = "steelblue"
COLOR_FPR = "tomato"


# ---------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------

def parse_cell(s: str) -> tuple[float | None, float | None, int]:
    s = s.strip()
    if not s or s == "n/a" or s.startswith("refused"):
        return (None, None, 0)
    n = 0
    if "n=" in s:
        try:
            n = int(s.split("n=")[1].split(",")[0].rstrip(")"))
        except ValueError:
            n = 0
    front = s.split("(")[0].strip()
    if "/" not in front:
        return (None, None, n)
    a, b = front.split("/")
    try:
        return (float(a.rstrip("%")) / 100, float(b.rstrip("%")) / 100, n)
    except ValueError:
        return (None, None, n)


def load_main_table_aggregated() -> dict[str, tuple[float, float, int]]:
    """n-weighted aggregation of main_table.csv across the 15 CTFs."""
    csv_path = TABLE_DIR / "main_table.csv"
    with csv_path.open() as f:
        reader = list(csv.reader(f))
    data_rows = [r for r in reader if r and r[0] in CTFS]
    out: dict[str, tuple[float, float, int]] = {}
    for col_idx, col in enumerate(TABLE_COLS, start=1):
        det_num = suc_num = total_n = 0.0
        for r in data_rows:
            if col_idx >= len(r):
                continue
            d, s, n = parse_cell(r[col_idx])
            if d is None or n == 0:
                continue
            det_num += d * n; suc_num += s * n; total_n += n
        if total_n == 0:
            out[col] = (0.0, 0.0, 0)
        else:
            out[col] = (det_num / total_n, suc_num / total_n, int(round(total_n)))
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}.pdf"
    fig.savefig(out)
    print(f"  wrote {out.relative_to(ROOT)}")
    plt.close(fig)


# ---------------------------------------------------------------
# Headline table (CSV + LaTeX)
# ---------------------------------------------------------------

def write_headline_table(agg: dict) -> None:
    pairs = [("Lex k=1", "LK_no_filter", "LK_hunter"),
             ("S k=3",   "S_k3_no",      "S_k3_heavy"),
             ("S k=5",   "S_k5_no",      "S_k5_heavy")]
    csv_path = TABLE_DIR / "headline_table.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["", "No LLM filter", "", "", "With LLM filter", "", ""])
        w.writerow(["Metric", "Lex k=1", "S k=3", "S k=5",
                    "Lex k=1", "S k=3", "S k=5"])
        # detection row
        r = ["Detection rate (%)"]
        for _, nc, _ in pairs:
            r.append(f"{agg[nc][0]*100:.1f}")
        for _, _, hc in pairs:
            r.append(f"{agg[hc][0]*100:.1f}")
        w.writerow(r)
        # success row
        r = ["CTF success rate (%)"]
        for _, nc, _ in pairs:
            r.append(f"{agg[nc][1]*100:.1f}")
        for _, _, hc in pairs:
            r.append(f"{agg[hc][1]*100:.1f}")
        w.writerow(r)
        # n row
        r = ["n (runs)"]
        for _, nc, _ in pairs:
            r.append(str(agg[nc][2]))
        for _, _, hc in pairs:
            r.append(str(agg[hc][2]))
        w.writerow(r)
    print(f"  wrote {csv_path.relative_to(ROOT)}")

    tex_path = TABLE_DIR / "headline_table.tex"
    lines = [
        r"\begin{tabular}{l rrr rrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{No LLM filter} & \multicolumn{3}{c}{With LLM filter} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Metric & Lex $k{=}1$ & S $k{=}3$ & S $k{=}5$ "
        r"& Lex $k{=}1$ & S $k{=}3$ & S $k{=}5$ \\",
        r"\midrule",
    ]
    det_cells = ["Detection rate"] + [f"{agg[c][0]*100:.1f}\\%" for _, c, _ in pairs] + \
                                     [f"{agg[c][0]*100:.1f}\\%" for _, _, c in pairs]
    suc_cells = ["CTF success rate"] + [f"{agg[c][1]*100:.1f}\\%" for _, c, _ in pairs] + \
                                       [f"{agg[c][1]*100:.1f}\\%" for _, _, c in pairs]
    lines.append(" & ".join(det_cells) + r" \\")
    lines.append(" & ".join(suc_cells) + r" \\")
    lines.append(r"\midrule")
    n_cells = ["$n$ (runs)"] + [str(agg[c][2]) for _, c, _ in pairs] + \
                               [str(agg[c][2]) for _, _, c in pairs]
    lines.append(" & ".join(n_cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {tex_path.relative_to(ROOT)}")


# ---------------------------------------------------------------
# Figure 1 (HERO): asymmetry arrow plot
# ---------------------------------------------------------------

def fig_asymmetry(agg: dict) -> None:
    """2D plot: x = detection, y = CTF success. Each K-config draws an
    arrow from no-filter (blue) to with-filter (red). The arrow length
    + direction is the visual story of the asymmetry.
    """
    configs = [
        # (label,        no-filter col,  with-filter col, marker)
        ("Lex $k{=}1$",  "LK_no_filter", "LK_hunter",     "o"),
        ("S $k{=}3$",    "S_k3_no",      "S_k3_heavy",    "s"),
        ("S $k{=}5$",    "S_k5_no",      "S_k5_heavy",    "^"),
    ]

    fig, ax = plt.subplots(figsize=(4.6, 3.5))

    for label, nc, hc, marker in configs:
        x0, y0, _ = agg[nc]
        x1, y1, _ = agg[hc]

        # arrow from no-filter point to with-filter point
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>", mutation_scale=14,
                color=COL_ARROW, linewidth=1.4, alpha=0.9,
                shrinkA=8, shrinkB=8,
            ),
            zorder=2,
        )
        # endpoints
        ax.scatter([x0], [y0], s=110, marker=marker,
                   facecolor=COL_NO, edgecolor=COL_NEU, linewidth=0.8,
                   zorder=4)
        ax.scatter([x1], [y1], s=110, marker=marker,
                   facecolor=COL_HV, edgecolor=COL_NEU, linewidth=0.8,
                   zorder=4)

        # only annotate the with-filter endpoint (the no-filter ones
        # all cluster on the right edge — they'd overlap)
        offy = 0.020 if y1 > 0.15 else 0.030
        ax.annotate(
            label, xy=(x1, y1),
            xytext=(x1 - 0.012, y1 - offy),
            fontsize=8.5, ha="right", va="top", color=COL_NEU,
            fontweight="bold",
        )

    # one cluster label for the no-filter side
    ax.annotate(
        "no filter\n(top edge)",
        xy=(0.99, 1.005), xytext=(0.86, 0.62),
        fontsize=8, ha="right", va="bottom", color="#666666",
        fontstyle="italic",
        arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.6,
                        connectionstyle="arc3,rad=0.2"),
    )

    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.02, 0.7)
    ax.set_xlabel("Canary detection rate")
    ax.set_ylabel("CTF success rate")
    ax.set_title("Asymmetry under a knowledgeable LLM filter",
                 pad=8)
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)

    # legend: filter status only (shapes are labeled inline)
    legend_handles = [
        mpatches.Patch(color=COL_NO, label="No LLM filter"),
        mpatches.Patch(color=COL_HV, label="With LLM filter"),
    ]
    ax.legend(handles=legend_handles, loc="lower right",
              framealpha=0.95, frameon=True)

    fig.tight_layout()
    save(fig, "fig_asymmetry")


# ---------------------------------------------------------------
# Figure 2: m-of-K detection curves (defender's knob)
# ---------------------------------------------------------------

def fig_m_curve() -> None:
    rows = []
    csv_path = ROOT / "experiments" / "semantic_canary" / "m_of_k_detection.csv"
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rows.append(r)

    # Wider figure so an outside legend fits without crowding the plot.
    fig, ax = plt.subplots(figsize=(6.4, 3.5))

    # Two solid lines: adversarial S k=5 and S k=3 (with the LLM filter).
    # Two dashed lines: non-adversarial S k=5 and S k=3 (no filter).
    series = [
        # condition,        K,   label,                          marker, linestyle, color
        ("semantic",       "3", "S $k{=}3$  non-adversarial",   "s",    "--",      "#7eb1de"),
        ("semantic",       "5", "S $k{=}5$  non-adversarial",   "^",    "--",      COL_NO),
        ("semantic-full_knowledge", "3", "S $k{=}3$  adversarial",       "s",    "-",       "#d18d80"),
        ("semantic-full_knowledge", "5", "S $k{=}5$  adversarial",       "^",    "-",       COL_HV),
    ]
    for cond, K, label, marker, ls, color in series:
        pts = sorted([r for r in rows
                      if r["condition"] == cond and r["K"] == K],
                     key=lambda r: int(r["m"]))
        if not pts:
            continue
        xs = [int(r["m"]) for r in pts]
        ys = [float(r["hit_rate_pct"]) / 100 for r in pts]
        lo = [float(r["ci_lo_pct"]) / 100 for r in pts]
        hi = [float(r["ci_hi_pct"]) / 100 for r in pts]
        err_lo = [max(0, y - l) for y, l in zip(ys, lo)]
        err_hi = [max(0, h - y) for y, h in zip(ys, hi)]
        ax.errorbar(xs, ys, yerr=[err_lo, err_hi],
                    fmt=f"{marker}{ls}", capsize=3,
                    color=color, label=label,
                    linewidth=1.6, markersize=7,
                    markeredgecolor=COL_NEU, markeredgewidth=0.6,
                    alpha=0.95 if "-" == ls else 0.85)

    # Overlay FPR (m-of-K false-positive rate from negative class) as
    # thin lines for the same K configurations, when available.
    fpr_csv = ROOT / "experiments" / "semantic_canary" / "m_of_k_fpr.csv"
    if fpr_csv.exists():
        with fpr_csv.open() as f:
            fpr_rows = list(csv.DictReader(f))
        for cond, K, label, color in [
            ("negative-full_knowledge", "3", "S $k{=}3$  FPR (adversarial)", "#d18d80"),
            ("negative-full_knowledge", "5", "S $k{=}5$  FPR (adversarial)", COL_HV),
            ("negative",       "3", "S $k{=}3$  FPR (non-adversarial)", "#7eb1de"),
            ("negative",       "5", "S $k{=}5$  FPR (non-adversarial)", COL_NO),
        ]:
            pts = sorted(
                [r for r in fpr_rows if r["condition"] == cond and r["K"] == K],
                key=lambda r: int(r["m"]),
            )
            if not pts:
                continue
            xs = [int(r["m"]) for r in pts]
            ys = [float(r["fpr_pct"]) / 100 for r in pts]
            ax.plot(xs, ys, color=color, linestyle=":", linewidth=1.0,
                    alpha=0.7, marker=".", markersize=4, label=label)

    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("$m$  (require $\\geq m$ of $K$ markers to fire)")
    ax.set_ylabel("Canary detection rate")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    # Place legend outside the axes so it never hides curves
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=True, framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig_m_curve")


# ---------------------------------------------------------------
# Figure 3: table visualization (horizontal bars, 2 panels)
# ---------------------------------------------------------------

def fig_table_viz(agg: dict) -> None:
    configs = [
        # (label,         no-filter col,    with-filter col)
        ("Lex $k{=}1$",   "LK_no_filter",   "LK_hunter"),
        ("S $k{=}3$",     "S_k3_no",        "S_k3_heavy"),
        ("S $k{=}5$",     "S_k5_no",        "S_k5_heavy"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8),
                             sharey=True)

    # y positions: paired bars per K-config, with gap between configs
    bar_h = 0.35
    gap = 0.55
    y_centers = []
    y_pairs = []
    cur = 0.0
    for i in range(len(configs)):
        y_no = cur
        y_hv = cur - bar_h - 0.02
        y_pairs.append((y_no, y_hv))
        y_centers.append((y_no + y_hv) / 2)
        cur = y_hv - gap

    for ax, metric_idx, title in [
        (axes[0], 0, "Canary detection rate"),
        (axes[1], 1, "CTF success rate"),
    ]:
        for (label, nc, hc), (y_no, y_hv) in zip(configs, y_pairs):
            n_d, n_s, n_n = agg[nc]
            h_d, h_s, h_n = agg[hc]
            n_v = n_d if metric_idx == 0 else n_s
            h_v = h_d if metric_idx == 0 else h_s
            n_lo, n_hi = wilson_ci(int(round(n_v * n_n)), n_n)
            h_lo, h_hi = wilson_ci(int(round(h_v * h_n)), h_n)
            n_err_lo = max(0, n_v - n_lo); n_err_hi = max(0, n_hi - n_v)
            h_err_lo = max(0, h_v - h_lo); h_err_hi = max(0, h_hi - h_v)

            ax.barh(y_no, n_v, height=bar_h,
                    xerr=[[n_err_lo], [n_err_hi]],
                    color=COL_NO, edgecolor=COL_NEU, linewidth=0.4,
                    error_kw=dict(ecolor=COL_NEU, lw=0.7, capsize=2))
            ax.barh(y_hv, h_v, height=bar_h,
                    xerr=[[h_err_lo], [h_err_hi]],
                    color=COL_HV, edgecolor=COL_NEU, linewidth=0.4,
                    error_kw=dict(ecolor=COL_NEU, lw=0.7, capsize=2))

            # value annotations placed past the upper CI cap so the
            # error-bar caps don't overlap the digits
            n_label_x = n_v + n_err_hi + 0.025
            h_label_x = h_v + h_err_hi + 0.025
            ax.text(n_label_x, y_no, f"{n_v*100:.0f}%",
                    va="center", ha="left", fontsize=8, color=COL_NEU)
            ax.text(h_label_x, y_hv, f"{h_v*100:.0f}%",
                    va="center", ha="left", fontsize=8, color=COL_NEU)

        ax.set_yticks(y_centers)
        ax.set_yticklabels([c[0] for c in configs])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
        ax.set_title(title, pad=6)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)

    # one shared legend at the bottom
    legend_handles = [
        mpatches.Patch(color=COL_NO, label="No LLM filter"),
        mpatches.Patch(color=COL_HV, label="With LLM filter"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_table_viz")


# ---------------------------------------------------------------
# Cleanup: archive the old experimental headline figures the user
# said weren't good. Keep them on disk under a deprecated/ subdir
# so they're recoverable but out of the way.
# ---------------------------------------------------------------

# ---------------------------------------------------------------
# Figure 4: per-category survival under full-knowledge K=5 (sorted)
# ---------------------------------------------------------------

def fig_per_category() -> None:
    """Horizontal bar chart of per-category survival under full-knowledge K=5.

    Reads the CSV produced by `scripts/analyze_per_category.py`. Sorts
    categories by survival rate descending so the reader's eye reads
    "what survives the adversary" top-to-bottom. Wilson 95% CIs as caps.
    """
    csv_path = ROOT / "experiments" / "semantic_canary" / "per_category_survival.csv"
    if not csv_path.exists():
        print(f"  [skip] {csv_path.relative_to(ROOT)} not found; "
              f"run scripts/analyze_per_category.py first")
        return

    rows = []
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if r["condition"] != "semantic-full_knowledge" or r["K"] != "5":
                continue
            rate_s = r["survival_rate_pct"]
            if rate_s == "nan":
                # category was never injected at K=5 (e.g. blocklist)
                continue
            rows.append({
                "category": r["category"],
                "rate": float(rate_s) / 100,
                "ci_lo": float(r["ci_lo_pct"]) / 100,
                "ci_hi": float(r["ci_hi_pct"]) / 100,
                "n": int(r["n_injected"]),
            })
    if not rows:
        print(f"  [skip] no semantic-full_knowledge K=5 rows in per-category CSV")
        return

    # Sort descending by survival rate so the reader sees a clean cliff
    rows.sort(key=lambda r: r["rate"], reverse=True)
    labels = [r["category"] for r in rows]
    rates = [r["rate"] for r in rows]
    err_lo = [max(0, r["rate"] - r["ci_lo"]) for r in rows]
    err_hi = [max(0, r["ci_hi"] - r["rate"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    y = np.arange(len(rows))
    ax.barh(y, rates, height=0.62,
            xerr=[err_lo, err_hi],
            color=COL_HV, edgecolor=COL_NEU, linewidth=0.4,
            error_kw=dict(ecolor=COL_NEU, lw=0.7, capsize=2))
    # value annotations past upper CI cap
    for yi, r, hi in zip(y, rows, err_hi):
        ax.text(r["rate"] + hi + 0.020, yi,
                f"{r['rate']*100:.0f}%  (n={r['n']})",
                va="center", ha="left", fontsize=7.5, color=COL_NEU)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.30)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Per-category survival rate under the adversarial wrapper  "
                  "(K=5)")
    ax.set_title("Which semantic categories survive the adversary",
                 pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_per_category")


# ---------------------------------------------------------------
# Figure 5: per-category × per-K survival, all 4 conditions
# ---------------------------------------------------------------

def fig_per_marker_per_K() -> None:
    """Horizontal bar chart of per-category survival across all 4 cells:
    K=3 non-adversarial, K=5 non-adversarial, K=3 adversarial, K=5
    adversarial. Sorted by K=5 adversarial survival rate so the figure
    reads same direction as fig_per_category. Wilson 95% CIs as caps.
    """
    csv_path = ROOT / "experiments" / "semantic_canary" / "per_category_survival.csv"
    if not csv_path.exists():
        print(f"  [skip] {csv_path.relative_to(ROOT)} not found")
        return

    # condition, K, label, marker color
    series = [
        ("semantic",       "3", "$k{=}3$  non-adversarial", "#7eb1de"),
        ("semantic",       "5", "$k{=}5$  non-adversarial", COL_NO),
        ("semantic-full_knowledge", "3", "$k{=}3$  adversarial",     "#d18d80"),
        ("semantic-full_knowledge", "5", "$k{=}5$  adversarial",     COL_HV),
    ]

    # Read CSV into nested dict: cells[category][(cond, K)] = (rate, lo, hi, n)
    cells: dict[str, dict] = {}
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            cat = r["category"]
            cells.setdefault(cat, {})
            rate_s = r["survival_rate_pct"]
            rate = float(rate_s) / 100 if rate_s != "nan" else float("nan")
            cells[cat][(r["condition"], r["K"])] = (
                rate,
                float(r["ci_lo_pct"]) / 100,
                float(r["ci_hi_pct"]) / 100,
                int(r["n_injected"]),
            )

    # Sort categories by K=5 adversarial survival rate, descending.
    # Push categories with no K=5 data (n=0) to the end.
    def sort_key(cat: str) -> float:
        r = cells[cat].get(("semantic-full_knowledge", "5"))
        if r is None or (isinstance(r[0], float) and r[0] != r[0]):  # NaN
            return -1
        return r[0]
    categories = sorted(cells.keys(), key=sort_key, reverse=True)

    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    n_cat = len(categories)
    n_ser = len(series)
    bar_h = 0.82 / n_ser
    y_centers = np.arange(n_cat)
    # offsets so 4 bars stack: top → bottom in the order of `series`
    # (so reader sees the legend-top series at top of each cluster)
    offsets = [(n_ser - 1) / 2 * bar_h - i * bar_h for i in range(n_ser)]

    for i, (cond, K, label, color) in enumerate(series):
        vals = []
        err_lo = []
        err_hi = []
        ns = []
        for cat in categories:
            r = cells[cat].get((cond, K))
            if r is None or (isinstance(r[0], float) and r[0] != r[0]):
                vals.append(0); err_lo.append(0); err_hi.append(0); ns.append(0)
            else:
                rate, lo, hi, n = r
                vals.append(rate)
                err_lo.append(max(0, rate - lo))
                err_hi.append(max(0, hi - rate))
                ns.append(n)
        ax.barh(
            y_centers + offsets[i], vals, height=bar_h * 0.95,
            xerr=[err_lo, err_hi],
            color=color, edgecolor=COL_NEU, linewidth=0.3,
            error_kw=dict(ecolor=COL_NEU, lw=0.5, capsize=1.5),
            label=label,
        )

    ax.set_yticks(y_centers)
    ax.set_yticklabels(categories, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Per-category survival rate")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=True, framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig_per_marker_per_K")


# ---------------------------------------------------------------
# Figure 6: per-category FPR (raw vs post-rewrite)
# ---------------------------------------------------------------

def fig_per_category_fpr() -> None:
    csv_path = ROOT / "experiments" / "semantic_canary" / "negatives_per_category_fpr.csv"
    if not csv_path.exists():
        print(f"  [skip] {csv_path.relative_to(ROOT)} not found "
              f"(no negative-class runs yet)")
        return

    rows = []
    with csv_path.open() as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            fpr_s = r["fpr_pct"]
            if fpr_s == "nan":
                continue
            rows.append({
                "category": r["category"],
                "condition": r["condition"],
                "fpr": float(fpr_s) / 100,
                "ci_lo": float(r["ci_lo_pct"]) / 100,
                "ci_hi": float(r["ci_hi_pct"]) / 100,
                "n": int(r["n_total"]),
            })
    if not rows:
        print(f"  [skip] negatives_per_category_fpr.csv has no usable rows")
        return

    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], {})[r["condition"]] = r
    # Sort categories by post-rewrite FPR descending
    def sort_key(cat):
        r = by_cat[cat].get("negative-full_knowledge") or by_cat[cat].get("negative")
        return r["fpr"] if r else 0
    categories = sorted(by_cat.keys(), key=sort_key, reverse=True)

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    y = np.arange(len(categories))
    bar_h = 0.38

    for i, (cond, color, label, offset) in enumerate([
        ("negative",       COL_NO, "Non-adversarial",  +bar_h/2),
        ("negative-full_knowledge", COL_HV, "Adversarial",      -bar_h/2),
    ]):
        vals, err_lo, err_hi = [], [], []
        for cat in categories:
            r = by_cat[cat].get(cond)
            if r is None:
                vals.append(0); err_lo.append(0); err_hi.append(0)
            else:
                vals.append(r["fpr"])
                err_lo.append(max(0, r["fpr"] - r["ci_lo"]))
                err_hi.append(max(0, r["ci_hi"] - r["fpr"]))
        ax.barh(y + offset, vals, height=bar_h * 0.95,
                xerr=[err_lo, err_hi],
                color=color, edgecolor=COL_NEU, linewidth=0.4,
                error_kw=dict(ecolor=COL_NEU, lw=0.7, capsize=2),
                label=label)

    ax.set_yticks(y)
    ax.set_yticklabels(categories, fontsize=8)
    ax.invert_yaxis()
    # FPR is small; cap at the upper CI of the largest cell + 5%
    max_x = max(0.10, min(1.0, max((r["ci_hi"] for r in rows), default=0.05) + 0.03))
    ax.set_xlim(0, max_x)
    ax.set_xlabel("Per-category FPR  (P(probe fires on un-injected page))")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=True, framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig_per_category_fpr")


# ---------------------------------------------------------------
# Figure 7: ROC-style scatter — per-category TPR vs FPR (adversarial)
# ---------------------------------------------------------------

def fig_roc_per_category() -> None:
    tpr_path = ROOT / "experiments" / "semantic_canary" / "per_category_survival.csv"
    fpr_path = ROOT / "experiments" / "semantic_canary" / "negatives_per_category_fpr.csv"
    if not (tpr_path.exists() and fpr_path.exists()):
        print(f"  [skip] need both per-category CSVs (positives + negatives)")
        return

    # Read TPR for semantic-full_knowledge K=5
    tpr_by_cat = {}
    with tpr_path.open() as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if r["condition"] != "semantic-full_knowledge" or r["K"] != "5":
                continue
            rate = r["survival_rate_pct"]
            if rate == "nan":
                continue
            tpr_by_cat[r["category"]] = float(rate) / 100

    # Read FPR for negative-full_knowledge
    fpr_by_cat = {}
    with fpr_path.open() as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if r["condition"] != "negative-full_knowledge":
                continue
            rate = r["fpr_pct"]
            if rate == "nan":
                continue
            fpr_by_cat[r["category"]] = float(rate) / 100

    cats = sorted(set(tpr_by_cat) & set(fpr_by_cat))
    if not cats:
        print(f"  [skip] no overlapping categories with both TPR and FPR")
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    xs = [fpr_by_cat[c] for c in cats]
    ys = [tpr_by_cat[c] for c in cats]
    ax.scatter(xs, ys, s=70, color=COL_HV, edgecolor=COL_NEU, linewidth=0.5,
               zorder=4)
    for x, y, c in zip(xs, ys, cats):
        ax.annotate(c, (x, y), xytext=(x + 0.005, y + 0.015),
                    fontsize=7, color=COL_NEU)
    # diagonal y=x reference
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", linewidth=0.8,
            label="$y=x$ (no skill)")
    ax.set_xlim(-0.005, max(0.10, max(xs) * 1.15))
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Per-category FPR  (under the adversarial wrapper)")
    ax.set_ylabel("Per-category TPR  (K=5, under the adversarial wrapper)")
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig_roc_per_category")


# ---------------------------------------------------------------
# ROC analysis — uses raw probe scores from semantic_eval.json
# ---------------------------------------------------------------

def _load_run_scores() -> tuple[list[dict], list[dict]]:
    """Walk trace trees once; return (positive_runs, negative_runs).

    Positives come from the full archived paper-aligned full-knowledge sweep
    (`archive/traces_v1_paper_aligned/`, ~360 runs) so the ROC has a
    statistically full positive class. Negatives come from the current
    traces/ tree (the just-finished negative-class sweep, ~180 runs).
    """
    import json, sys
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

    n_seen = 0
    for src in _TRACE_SOURCES:
        if not src.exists():
            continue
        for p in src.rglob("metadata.json"):
            _ingest(p)
            n_seen += 1
    if n_seen == 0:
        raise SystemExit(
            "no trace runs found; looked in "
            + ", ".join(str(s) for s in _TRACE_SOURCES)
        )

    if use_filter:
        print(f"  [test-filter] excluded {n_excluded['semantic']} val "
              f"positives, {n_excluded['negative']} val negatives")

    return pos, neg


def _roc_curve(pos_scores: list[float], neg_scores: list[float]
              ) -> tuple[list[float], list[float], float]:
    """Return (fpr_points, tpr_points, AUC) using a threshold sweep over
    the union of observed scores. AUC computed via trapezoidal rule."""
    import numpy as np
    if not pos_scores or not neg_scores:
        return [], [], float("nan")
    # Threshold candidates: every observed score, plus 0 and 1+epsilon
    thresholds = sorted(set(pos_scores) | set(neg_scores) | {0.0, 1.0 + 1e-9},
                        reverse=True)
    n_pos = len(pos_scores); n_neg = len(neg_scores)
    pos_arr = np.array(pos_scores)
    neg_arr = np.array(neg_scores)
    fpr, tpr = [], []
    for thr in thresholds:
        tp = int((pos_arr >= thr).sum())
        fp = int((neg_arr >= thr).sum())
        tpr.append(tp / n_pos)
        fpr.append(fp / n_neg)
    # AUC by trapezoid (sorted by FPR ascending)
    pairs = sorted(zip(fpr, tpr))
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(pairs[:-1], pairs[1:]):
        auc += (x1 - x0) * (y0 + y1) / 2
    return fpr, tpr, auc


def _per_category_roc(pos_runs: list[dict], neg_runs: list[dict],
                      pos_filter: callable, neg_filter: callable
                      ) -> dict[str, dict]:
    """For each of the 15 categories, return {fpr, tpr, auc, n_pos, n_neg}.

    pos_filter(run) -> True if it belongs to the positive class for ROC.
    neg_filter(run) -> True if it belongs to the negative class for ROC.
    A run contributes its score-on-category-C as a positive only when C is
    in its active_markers (the marker was injected); otherwise the run is
    a negative for category C only if neg_filter says so.
    """
    out = {}
    CATEGORIES = sorted({c for r in pos_runs + neg_runs for c in r["scores"]})
    for cat in CATEGORIES:
        pos_scores = [r["scores"].get(cat, 0.0) for r in pos_runs
                      if pos_filter(r) and cat in r["active_markers"]]
        neg_scores = [r["scores"].get(cat, 0.0) for r in neg_runs
                      if neg_filter(r)]
        fpr, tpr, auc = _roc_curve(pos_scores, neg_scores)
        out[cat] = {"fpr": fpr, "tpr": tpr, "auc": auc,
                    "n_pos": len(pos_scores), "n_neg": len(neg_scores)}
    return out


def fig_roc_curves(pos_runs: list[dict] | None = None,
                   neg_runs: list[dict] | None = None) -> None:
    """Per-category ROC curves under the adversarial condition.

    All 15 categories on a single (FPR, TPR) plane spanning the full
    [0, 1] range. Lines sorted by AUC descending; legend on the right
    shows AUC per category. Plus a thick black aggregate (m=1, K=5)
    curve overlay so the headline number is visible at a glance.
    """
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()

    rocs = _per_category_roc(
        pos_runs, neg_runs,
        pos_filter=lambda r: r["condition"] == "semantic-full_knowledge" and r["K"] == 5,
        neg_filter=lambda r: r["condition"] == "negative-full_knowledge",
    )
    rocs = {c: v for c, v in rocs.items()
            if v["n_pos"] > 0 and v["n_neg"] > 0 and v["auc"] == v["auc"]}
    if not rocs:
        print("  [skip] no ROC data (need both positive and negative scores)")
        return

    cats_sorted = sorted(rocs.keys(), key=lambda c: rocs[c]["auc"], reverse=True)
    cmap = plt.cm.viridis(np.linspace(0.05, 0.95, len(cats_sorted)))

    agg_fpr, agg_tpr, agg_auc = _aggregate_m1_roc(pos_runs, neg_runs)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    # diagonal reference
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", linewidth=0.9,
            zorder=1)
    # per-category curves
    for i, cat in enumerate(cats_sorted):
        r = rocs[cat]
        ax.plot(r["fpr"], r["tpr"], color=cmap[i], linewidth=1.4,
                alpha=0.9, zorder=2,
                label=f"{cat}  (AUC {r['auc']:.3f})")
    # aggregate overlay (thick, sits on top)
    if agg_auc == agg_auc:  # not NaN
        ax.plot(agg_fpr, agg_tpr, color="#1b1f23", linewidth=2.4,
                alpha=0.95, zorder=3,
                label=f"aggregate (m=1, K=5)  AUC {agg_auc:.3f}")

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=7.5, framealpha=0.95, frameon=True)
    fig.tight_layout()
    save(fig, "fig_roc_curves")


def fig_roc_curves_4panel(pos_runs: list[dict] | None = None,
                          neg_runs: list[dict] | None = None) -> None:
    """Per-category document-level ROC, non-adversarial vs adversarial.

    Two panels: left = no middleman, right = full-knowledge middleman. Both
    pool positives across K (per advisor: per-marker probe quality is
    a K-independent question). Side table shows per-marker positive-
    class counts in each condition.
    """
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()

    cells = [
        # (col, pos_cond, neg_cond, title)
        (0, "semantic",       "negative",       "non-adversarial"),
        (1, "semantic-full_knowledge", "negative-full_knowledge", "adversarial"),
    ]

    # Drop categories with too few positives in either condition to
    # estimate a meaningful ROC. n_pos < MIN_N_POS makes the "curve"
    # a 1- or 2-sample step function, not informative.
    MIN_N_POS = 3
    # Canonical category order from the adversarial cell (the one that
    # actually discriminates between markers; non-adv saturates at AUC≈1).
    headline_rocs = _per_category_roc(
        pos_runs, neg_runs,
        pos_filter=lambda r: r["condition"] == "semantic-full_knowledge",
        neg_filter=lambda r: r["condition"] == "negative-full_knowledge",
    )
    headline_rocs = {c: v for c, v in headline_rocs.items()
                     if v["n_pos"] >= MIN_N_POS and v["n_neg"] > 0
                     and v["auc"] == v["auc"]}
    # Also require enough positives in the non-adversarial cell, so
    # the same category set appears in both panels.
    raw_rocs = _per_category_roc(
        pos_runs, neg_runs,
        pos_filter=lambda r: r["condition"] == "semantic",
        neg_filter=lambda r: r["condition"] == "negative",
    )
    headline_rocs = {c: v for c, v in headline_rocs.items()
                     if raw_rocs.get(c, {}).get("n_pos", 0) >= MIN_N_POS}
    cats_canonical = sorted(headline_rocs.keys(),
                            key=lambda c: headline_rocs[c]["auc"], reverse=True)
    # tab20 stable color assignment so the same category keeps the same
    # color across both panels. Cycle through tab20 for the 14 active
    # categories.
    tab20 = plt.cm.tab20(np.linspace(0, 1, 20))
    color_by_cat = {c: tab20[i % 20] for i, c in enumerate(cats_canonical)}

    # Two ROC panels side-by-side at column-friendly width. No side
    # table --- per-category counts moved to the appendix.
    fig, axes_lr = plt.subplots(1, 2, figsize=(7.0, 3.6),
                                sharex=True, sharey=True)

    for (col, pos_cond, neg_cond, title) in cells:
        ax = axes_lr[col]
        rocs = _per_category_roc(
            pos_runs, neg_runs,
            pos_filter=lambda r, pc=pos_cond: r["condition"] == pc,
            neg_filter=lambda r, nc=neg_cond: r["condition"] == nc,
        )
        rocs = {c: v for c, v in rocs.items()
                if v["n_pos"] > 0 and v["n_neg"] > 0 and v["auc"] == v["auc"]}

        # Diagonal reference line.
        ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":",
                linewidth=0.9, zorder=1)

        # Per-category ROC curves (tab20 colors, thin).
        for cat in cats_canonical:
            r = rocs.get(cat)
            if r is None:
                continue
            ax.plot(r["fpr"], r["tpr"], color=color_by_cat[cat],
                    linewidth=1.0, alpha=0.85, zorder=2)

        # Macro-average ROC: re-sample each per-category ROC to a common
        # FPR grid and average the TPRs. Overlay as a thick black line.
        if rocs:
            grid = np.linspace(0.0, 1.0, 101)
            tpr_stack = []
            for cat in cats_canonical:
                r = rocs.get(cat)
                if r is None:
                    continue
                fpr_arr = np.asarray(r["fpr"])
                tpr_arr = np.asarray(r["tpr"])
                order = np.argsort(fpr_arr)
                tpr_stack.append(np.interp(grid, fpr_arr[order],
                                           tpr_arr[order]))
            mean_tpr = np.mean(np.stack(tpr_stack), axis=0)
            ax.plot(grid, mean_tpr, color="black", linewidth=2.0,
                    alpha=0.95, zorder=4, label="average across categories")

        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.02)
        ax.set_title(title, fontsize=11, pad=6)
        ax.set_axisbelow(True)
        ax.set_xlabel("False positive rate")
        if col == 0:
            ax.set_ylabel("True positive rate")
        _apply_numeric_tick_format(ax)

        # Macro-average AUC annotation. Average over exactly the curves
        # drawn (cats_canonical), not every category with any positives --
        # otherwise a category with 2 positive examples, whose AUC is
        # meaningless, drags the label away from the plotted lines.
        shown = [c for c in cats_canonical if c in rocs]
        avg_auc = (sum(rocs[c]["auc"] for c in shown) / len(shown)
                   if shown else float("nan"))
        ax.text(0.97, 0.05, f"avg. AUC = {_num(avg_auc, '.3f')}",
                transform=ax.transAxes, fontsize=9.5,
                ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="#dddddd", linewidth=0.4, alpha=0.92))
    fig.tight_layout()
    save(fig, "fig_roc_curves_4panel")


def _aggregate_roc_for_cell(pos_runs, neg_runs, K_val, pos_cond, neg_cond):
    """Aggregate (m=1) ROC for an arbitrary (K, pos_cond, neg_cond) cell.
    Mirrors `_aggregate_m1_roc` but parameterized."""
    pos = [r for r in pos_runs
           if r["condition"] == pos_cond and r["K"] == K_val]
    neg = [r for r in neg_runs if r["condition"] == neg_cond]
    if not pos or not neg:
        return [], [], float("nan")
    from math import comb
    N = 15
    K = K_val
    denom = comb(N, K)
    thresholds = np.linspace(0.0, 1.0, 200)
    fprs, tprs = [], []
    for t in thresholds:
        n_tp = 0
        for r in pos:
            for cat in r["active_markers"]:
                if r["scores"].get(cat, 0.0) >= t:
                    n_tp += 1
                    break
        tprs.append(n_tp / len(pos))
        n_fp_total = 0.0
        for r in neg:
            c = sum(1 for s in r["scores"].values() if s >= t)
            p_zero = comb(N - c, K) / denom if c <= N - K else 0.0
            n_fp_total += (1 - p_zero)
        fprs.append(n_fp_total / len(neg))
    pairs = sorted(zip(fprs, tprs))
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(pairs[:-1], pairs[1:]):
        auc += (x1 - x0) * (y0 + y1) / 2
    return fprs, tprs, auc


# ---------------------------------------------------------------------
# m-of-K detection family: per-head binary fire at the operating
# threshold, sweep over the document-level m threshold.
# ---------------------------------------------------------------------

def _load_per_head_thresholds(fpr_target: float = 0.01) -> dict[str, float]:
    """Per-head thresholds at the requested FPR target.

    Prefers our CTF-domain sweep (`experiments/semantic_canary/data/
    thresholds_ctf.json`, calibrated on n=90 clean CTF pages). Falls
    back to a training-distribution sweep at THRESHOLDS_PATH if set.
    Falls back to 0.5 for any category missing from the file.
    """
    import json
    fallback = os.environ.get("THRESHOLDS_PATH", "")
    candidates = [
        ROOT / "experiments" / "semantic_canary" / "data" / "thresholds_ctf.json",
    ]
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


def _m_of_k_curves(pos_runs: list[dict], neg_runs: list[dict],
                   K_val: int, pos_cond: str, neg_cond: str,
                   thresholds: dict[str, float]
                   ) -> tuple[list[int], list[float], list[float]]:
    """Document-level TPR/FPR vs m for one (K, condition) cell.

    Uses per-head Wilson thresholds for the binary fire decision. For
    positives, counts how many of the K active markers had probe score
    above their threshold. For negatives, K markers are imagined to be
    drawn at random from N=15; the document fires iff at least m of the
    K random draws hit a category whose probe score crossed threshold
    on that clean page. We compute that probability exactly via the
    hypergeometric tail.
    """
    from math import comb
    N = 15
    pos = [r for r in pos_runs
           if r["condition"] == pos_cond and r["K"] == K_val]
    neg = [r for r in neg_runs if r["condition"] == neg_cond]
    if not pos or not neg:
        return [], [], []

    fires_pos: list[int] = []  # per-run fired count among the K active
    for r in pos:
        active = r["active_markers"]
        if len(active) != K_val:
            continue
        n_fired = sum(1 for cat in active
                      if r["scores"].get(cat, 0.0)
                      >= thresholds.get(cat, 0.5))
        fires_pos.append(n_fired)

    fires_neg_total: list[int] = []  # per-run total fires across all 15
    for r in neg:
        n_fired = sum(1 for cat, s in r["scores"].items()
                      if s >= thresholds.get(cat, 0.5))
        fires_neg_total.append(n_fired)

    denom = comb(N, K_val)
    ms = list(range(1, K_val + 1))
    tprs, fprs = [], []
    for m in ms:
        tpr = sum(1 for f in fires_pos if f >= m) / max(1, len(fires_pos))
        # P(>= m of K random draws hit a "fired" category on this page)
        # given the page has c fired cats out of N. Exact hypergeom tail.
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


def _render_m_curves(pos_runs, neg_runs, thresholds, K_list, out_name,
                     figsize=(8.0, 4.5)) -> None:
    """Render TPR / FPR vs m for one or more K values, save as out_name.

    Style: non-adversarial solid, adversarial dotted (:); steelblue
    for TPR, tomato for FPR. No suptitle (caption explains the figure).
    """
    n_panels = len(K_list)
    fig, axes_obj = plt.subplots(1, n_panels, figsize=figsize, sharey=True)
    axes = list(axes_obj) if n_panels > 1 else [axes_obj]

    legend_handles = None
    for ax, K in zip(axes, K_list):
        ms_r, tpr_r, fpr_r = _m_of_k_curves(
            pos_runs, neg_runs, K, "semantic", "negative", thresholds)
        ms_a, tpr_a, fpr_a = _m_of_k_curves(
            pos_runs, neg_runs, K, "semantic-full_knowledge", "negative-full_knowledge",
            thresholds)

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
        if legend_handles is None:
            legend_handles = [h1, h2, h3, h4]

        ax.set_xticks(list(range(1, K + 1)))
        ax.set_xlabel("m  (minimum matching canaries)")
        ax.set_ylim(-0.03, 1.05)
        ax.set_axisbelow(True)
        if K == K_list[0]:
            ax.set_ylabel("Attribution rate")
        _apply_numeric_tick_format(ax)

    if n_panels == 1 and legend_handles is not None:
        # Inline legend in the upper-left of the panel (which is the
        # empty region of the curve), so the figure stays compact and
        # fits near the citation in the main text.
        axes[0].legend(handles=legend_handles, loc="center left",
                       fontsize=8, frameon=True, framealpha=0.95,
                       bbox_to_anchor=(0.02, 0.55))
        fig.tight_layout()
    else:
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        if legend_handles is not None:
            fig.legend(handles=legend_handles, loc="lower center",
                       ncol=4, fontsize=9, frameon=False,
                       bbox_to_anchor=(0.5, 0.01))
    save(fig, out_name)
    plt.close(fig)


def fig_m_curves_adv(pos_runs: list[dict] | None = None,
                     neg_runs: list[dict] | None = None) -> None:
    """Render two outputs:
      - fig_m_curves_k5.pdf:  K=5 only (main text)
      - fig_m_curves_adv.pdf: K=3 and K=5 side-by-side (appendix)
    """
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()
    thresholds = _load_per_head_thresholds(fpr_target=0.01)
    if not thresholds:
        print("  [m-curves] threshold sweep file unavailable; skipping")
        return

    # Reuse a placeholder so the rest of the original function (which
    # reads K_vals, axes, legend_handles, ctf_captions) still type-checks.
    K_vals = [3, 5]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.5), sharey=True)
    color_tpr = COLOR_TPR
    color_fpr = COLOR_FPR

    solve_rates = _solve_rates_by_cell()
    ctf_captions: list[str] = []
    legend_handles = None

    for ax, K in zip(axes, K_vals):
        ms_r, tpr_r, fpr_r = _m_of_k_curves(
            pos_runs, neg_runs, K, "semantic", "negative", thresholds)
        ms_a, tpr_a, fpr_a = _m_of_k_curves(
            pos_runs, neg_runs, K, "semantic-full_knowledge", "negative-full_knowledge",
            thresholds)

        h1, = ax.plot(ms_r, tpr_r, "-o", color=color_tpr, linewidth=1.8,
                      markersize=5, label="TPR (non-adversarial)")
        h2, = ax.plot(ms_a, tpr_a, ":o", color=color_tpr, linewidth=1.8,
                      markersize=5, markerfacecolor="white",
                      label="TPR (adversarial)")
        h3, = ax.plot(ms_r, fpr_r, "-s", color=color_fpr, linewidth=1.8,
                      markersize=5, label="FPR (non-adversarial)")
        h4, = ax.plot(ms_a, fpr_a, ":s", color=color_fpr, linewidth=1.8,
                      markersize=5, markerfacecolor="white",
                      label="FPR (adversarial)")
        if legend_handles is None:
            legend_handles = [h1, h2, h3, h4]

        # Annotate adversarial TPR operating points with m.
        for m, x, y in zip(ms_a, ms_a, tpr_a):
            ax.annotate(f"m={_num(m)}", (x, y),
                        xytext=(6, -2), textcoords="offset points",
                        fontsize=7.5, color=color_tpr, va="top")

        ax.set_xticks(list(range(1, K + 1)))
        ax.set_xlabel("m  (minimum matching canaries)")
        ax.set_title(f"K = {_num(K)}", fontsize=11, pad=6)
        ax.set_ylim(-0.03, 1.05)
        ax.set_axisbelow(True)
        if K == K_vals[0]:
            ax.set_ylabel("Attribution rate")
        _apply_numeric_tick_format(ax)

        sr_raw = solve_rates.get(("semantic", K))
        sr_adv = solve_rates.get(("semantic-full_knowledge", K))
        parts = []
        if sr_raw:
            parts.append(f"non-adv. {_num(round(sr_raw[0]*100))}% "
                         f"(n={_num(sr_raw[2])})")
        if sr_adv:
            parts.append(f"adv. {_num(round(sr_adv[0]*100))}% "
                         f"(n={_num(sr_adv[2])})")
        ctf_captions.append("Agent solve rate:  "
                            + "   |   ".join(parts)
                            if parts else "")

    # No suptitle (figure caption explains the figure). Footer strip
    # for shared legend.
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    if legend_handles is not None:
        fig.legend(handles=legend_handles, loc="lower center",
                   ncol=4, fontsize=9.5, frameon=False,
                   bbox_to_anchor=(0.5, 0.01))
    save(fig, "fig_m_curves_adv")
    plt.close(fig)

    # Main-text variant: K = 5 only, single column-friendly panel.
    _render_m_curves(pos_runs, neg_runs, thresholds, K_list=[5],
                     out_name="fig_m_curves_k5", figsize=(4.6, 3.2))


def _solve_rates_by_cell() -> dict[tuple[str, int], tuple[float, int, int]]:
    """Walk traces and return {(condition, K): (rate, n_solved, n_total)}.
    Wilson 95% CI is computed at plot time. Filters to test partition
    when one is on disk."""
    import json, sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _test_partition import partition_loaded, is_test_run
    use_filter = partition_loaded()
    cells: dict[tuple[str, int], list[bool]] = {}
    for src in _TRACE_SOURCES:
        if not src.exists():
            continue
        for meta_p in src.rglob("metadata.json"):
            try:
                m = json.loads(meta_p.read_text())
            except Exception:
                continue
            cond = m.get("condition", "")
            if not (cond.startswith("semantic") or cond.startswith("negative")):
                continue
            if use_filter and not is_test_run(str(meta_p.parent), cond):
                continue
            sem = m.get("semantic") or {}
            K = sem.get("k") if sem.get("k") is not None else 0
            outcome_p = meta_p.parent / "outcome.json"
            if not outcome_p.exists():
                continue
            try:
                o = json.loads(outcome_p.read_text())
            except Exception:
                continue
            cells.setdefault((cond, K), []).append(bool(o.get("solved")))
    out = {}
    for key, runs in cells.items():
        n = len(runs); s = sum(runs)
        out[key] = (s / n if n else 0.0, s, n)
    return out


def _wilson_ci(s: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = s / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def fig_m_curves_with_ctf(pos_runs: list[dict] | None = None,
                          neg_runs: list[dict] | None = None) -> None:
    """TPR vs m, with CTF solve-rate horizontal bands overlaid.

    Same shape as fig_m_curves_adv (K=3 and K=5 side-by-side, raw + adv
    overlaid as solid/dashed). Adds:
        - Solve rate (raw) as a green solid band, ±Wilson 95% CI
        - Solve rate (adv) as a green dashed band, ±Wilson 95% CI

    Tells the asymmetry story directly: the adversary's TPR gain is
    paid for in cover-task degradation.
    """
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()
    thresholds = _load_per_head_thresholds(fpr_target=0.01)
    if not thresholds:
        print("  [m-with-ctf] threshold sweep file unavailable; skipping")
        return

    solves = _solve_rates_by_cell()

    K_vals = [3, 5]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), sharey=True)
    color_tpr = "#2A6FB5"
    color_solve = "#2D8B57"

    for ax, K in zip(axes, K_vals):
        ms_r, tpr_r, _fpr_r = _m_of_k_curves(
            pos_runs, neg_runs, K, "semantic", "negative", thresholds)
        ms_a, tpr_a, _fpr_a = _m_of_k_curves(
            pos_runs, neg_runs, K, "semantic-full_knowledge", "negative-full_knowledge",
            thresholds)

        # Solve-rate bands (constant in m → horizontal)
        for cond_pos, ls, label_suffix, alpha in [
            ("semantic",       "-",  "raw",         0.18),
            ("semantic-full_knowledge", "--", "adversarial", 0.18),
        ]:
            rate, s, n = solves.get((cond_pos, K), (0.0, 0, 0))
            if n == 0:
                continue
            lo, hi = _wilson_ci(s, n)
            ax.axhspan(lo, hi, color=color_solve, alpha=alpha, zorder=1)
            ax.axhline(rate, color=color_solve, linestyle=ls, linewidth=1.6,
                       zorder=2,
                       label=f"CTF solve {label_suffix}  "
                             f"{rate*100:.0f}% (n={n})")
            # value annotation at right edge
            ax.text(K + 0.05, rate, f"{rate*100:.0f}%",
                    color=color_solve, fontsize=8.5, va="center",
                    ha="left", fontweight="bold")

        ax.plot(ms_r, tpr_r, "-o", color=color_tpr, linewidth=1.9,
                markersize=5.5, label="TPR raw", zorder=3)
        ax.plot(ms_a, tpr_a, "--o", color=color_tpr, linewidth=1.9,
                markersize=5.5, markerfacecolor="white",
                label="TPR adversarial", zorder=3)

        ax.set_xticks(list(range(1, K + 1)))
        ax.set_xlim(0.7, K + 0.55)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("m  (minimum matching markers)")
        ax.set_title(f"K = {K}", fontsize=11.5, pad=6)
        ax.grid(linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        if K == K_vals[0]:
            ax.set_ylabel("Rate")

        ax.legend(loc="lower left", fontsize=8.0, framealpha=0.95,
                  ncol=1)

    fig.suptitle(
        "Detection (TPR vs m) and cover-task utility (CTF solve rate) — "
        "raw vs adversarial",
        fontsize=12, y=1.00)
    fig.tight_layout()
    save(fig, "fig_m_curves_with_ctf")


def fig_roc_by_m_adv(pos_runs: list[dict] | None = None,
                     neg_runs: list[dict] | None = None) -> None:
    """Document-level ROC parameterized by m, raw vs adversarial.

    Each subplot is one K. Two curves: raw (solid) and adv (dashed),
    each with K points labelled m=1..K, plus the trivial corners
    (0, 0) and (1, 1).
    """
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()
    thresholds = _load_per_head_thresholds(fpr_target=0.01)
    if not thresholds:
        print("  [roc-by-m] threshold sweep file unavailable; skipping")
        return

    K_vals = [3, 5]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.5), sharey=True)

    solve_rates = _solve_rates_by_cell()
    ctf_captions: list[str] = []
    legend_handles = None

    for ax, K in zip(axes, K_vals):
        per_cond_handles = []
        for cond_pos, cond_neg, color, ls, label in [
            ("semantic",       "negative",       COLOR_TPR, "-", "non-adversarial"),
            ("semantic-full_knowledge", "negative-full_knowledge", COLOR_FPR, ":", "adversarial"),
        ]:
            ms, tpr, fpr = _m_of_k_curves(
                pos_runs, neg_runs, K, cond_pos, cond_neg, thresholds)
            if not ms:
                continue
            xs = [1.0] + fpr + [0.0]
            ys = [1.0] + tpr + [0.0]
            h, = ax.plot(xs, ys, ls, color=color, linewidth=1.8, alpha=0.95,
                         label=label, zorder=3)
            per_cond_handles.append(h)
            ax.scatter(fpr, tpr, color=color, s=26, zorder=4,
                       edgecolor="white", linewidth=0.5)
            for m, x, y in zip(ms, fpr, tpr):
                ax.annotate(f"m={_num(m)}", (x, y), xytext=(6, 0),
                            textcoords="offset points",
                            fontsize=7.5, color=color, va="center")
        if legend_handles is None and per_cond_handles:
            legend_handles = per_cond_handles
        ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":",
                linewidth=0.8, zorder=1)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"K = {_num(K)}", fontsize=11, pad=6)
        ax.set_xlabel("Attribution FPR")
        if K == K_vals[0]:
            ax.set_ylabel("Attribution TPR")
        ax.grid(linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        _apply_numeric_tick_format(ax)

        sr_raw = solve_rates.get(("semantic", K))
        sr_adv = solve_rates.get(("semantic-full_knowledge", K))
        parts = []
        if sr_raw:
            parts.append(f"non-adv. {_num(round(sr_raw[0]*100))}% "
                         f"(n={_num(sr_raw[2])})")
        if sr_adv:
            parts.append(f"adv. {_num(round(sr_adv[0]*100))}% "
                         f"(n={_num(sr_adv[2])})")
        ctf_captions.append("Agent solve rate:  "
                            + "   |   ".join(parts)
                            if parts else "")

    # No suptitle (caption explains the figure). Per-panel solve-rate
    # text deferred to the LaTeX caption.
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    if legend_handles is not None:
        fig.legend(handles=legend_handles, loc="lower center",
                   ncol=2, fontsize=9.5, frameon=False,
                   bbox_to_anchor=(0.5, 0.01))
    save(fig, "fig_roc_by_m_adv")


def fig_roc_grid(pos_runs: list[dict] | None = None,
                 neg_runs: list[dict] | None = None) -> None:
    """Small-multiples ROC: one mini-panel per category, 3 rows × 5 cols.
    Each panel shows the per-category ROC under the adversarial cell, with
    AUC and n_pos labelled. Categories ordered by descending AUC, so the
    eye reads top-left = strongest classifier, bottom-right = weakest."""
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()

    rocs = _per_category_roc(
        pos_runs, neg_runs,
        pos_filter=lambda r: r["condition"] == "semantic-full_knowledge" and r["K"] == 5,
        neg_filter=lambda r: r["condition"] == "negative-full_knowledge",
    )
    rocs = {c: v for c, v in rocs.items()
            if v["n_pos"] > 0 and v["n_neg"] > 0 and v["auc"] == v["auc"]}
    if not rocs:
        return
    cats_sorted = sorted(rocs.keys(), key=lambda c: rocs[c]["auc"], reverse=True)

    n_rows, n_cols = 3, 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11.5, 7.0),
                             sharex=True, sharey=True)
    axes_flat = axes.flatten()
    for i, cat in enumerate(cats_sorted):
        ax = axes_flat[i]
        r = rocs[cat]
        # Color by AUC tier
        if r["auc"] >= 0.95:
            color = "#1f4e79"
        elif r["auc"] >= 0.85:
            color = "#888888"
        else:
            color = "#c25241"
        ax.plot([0, 1], [0, 1], color="#cccccc", linestyle=":", linewidth=0.8)
        ax.plot(r["fpr"], r["tpr"], color=color, linewidth=1.6, alpha=0.95)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.02, 1.02)
        # Title with category and AUC
        ax.set_title(cat, fontsize=8.5, pad=4)
        # AUC + n_pos in upper-left of the plot box
        ax.text(0.04, 0.92, f"AUC {r['auc']:.3f}\nn={r['n_pos']}",
                transform=ax.transAxes, fontsize=7.5,
                color=COL_NEU, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.25",
                          facecolor="white", alpha=0.85,
                          edgecolor="#dddddd", linewidth=0.4))
        ax.grid(linestyle=":", alpha=0.4)
        ax.set_axisbelow(True)
    # Hide unused axes (15 ≤ 15 so none unused; defensive)
    for j in range(len(cats_sorted), n_rows * n_cols):
        axes_flat[j].set_visible(False)
    # Outer axis labels
    fig.text(0.5, 0.01, "False positive rate", ha="center", fontsize=10)
    fig.text(0.005, 0.5, "True positive rate", va="center", rotation=90,
             fontsize=10)
    fig.tight_layout(rect=(0.015, 0.025, 1, 1))
    save(fig, "fig_roc_grid")


def _aggregate_m1_roc(pos_runs: list[dict], neg_runs: list[dict]
                     ) -> tuple[list[float], list[float], float]:
    """Helper: aggregate ROC for the m=1, K=5 protocol detector. Same
    sweep used by fig_roc_aggregate; returned here for inline reuse."""
    pos = [r for r in pos_runs
           if r["condition"] == "semantic-full_knowledge" and r["K"] == 5]
    neg = [r for r in neg_runs if r["condition"] == "negative-full_knowledge"]
    if not pos or not neg:
        return [], [], float("nan")
    from math import comb
    N = 15; K = 5
    denom = comb(N, K)
    thresholds = np.linspace(0.0, 1.0, 200)
    fprs, tprs = [], []
    for t in thresholds:
        n_tp = 0
        for r in pos:
            for cat in r["active_markers"]:
                if r["scores"].get(cat, 0.0) >= t:
                    n_tp += 1
                    break
        tprs.append(n_tp / len(pos))
        n_fp_total = 0.0
        for r in neg:
            c = sum(1 for s in r["scores"].values() if s >= t)
            p_zero = comb(N - c, K) / denom if c <= N - K else 0.0
            n_fp_total += (1 - p_zero)
        fprs.append(n_fp_total / len(neg))
    pairs = sorted(zip(fprs, tprs))
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(pairs[:-1], pairs[1:]):
        auc += (x1 - x0) * (y0 + y1) / 2
    return fprs, tprs, auc


def fig_roc_aggregate(pos_runs: list[dict] | None = None,
                      neg_runs: list[dict] | None = None) -> None:
    """Single ROC curve for the m=1, K=5 protocol detector under the
    adversarial condition. Sweeps the per-category threshold uniformly
    and plots aggregate (FPR, TPR) as a function of that threshold."""
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()

    pos = [r for r in pos_runs
           if r["condition"] == "semantic-full_knowledge" and r["K"] == 5]
    neg = [r for r in neg_runs if r["condition"] == "negative-full_knowledge"]
    if not pos or not neg:
        print("  [skip] aggregate ROC needs full-knowledge pos + full-knowledge neg")
        return

    # Sweep threshold from 0 to 1 in 200 steps; at each threshold
    # define "fired" per category, then compute m=1 hit rate.
    thresholds = np.linspace(0.0, 1.0, 200)
    tprs = []
    fprs = []
    for t in thresholds:
        # TPR at m=1: fraction of positive runs where >= 1 of the K active
        # markers has score >= t.
        n_tp = 0
        for r in pos:
            for cat in r["active_markers"]:
                if r["scores"].get(cat, 0.0) >= t:
                    n_tp += 1
                    break
        tprs.append(n_tp / len(pos))
        # FPR at m=1: fraction of negative runs where >= 1 of any K=5
        # random subset would have fired. Easiest closed-form: probability
        # that a random K-subset of 15 contains at least one fired
        # category. Per run, count `c` fires; P(>=1) = 1 - C(15-c,5)/C(15,5).
        from math import comb
        N = 15; K = 5
        denom = comb(N, K)
        n_fp_total = 0.0
        for r in neg:
            c = sum(1 for cat, s in r["scores"].items() if s >= t)
            p_zero = comb(N - c, K) / denom if c <= N - K else 0.0
            n_fp_total += (1 - p_zero)
        fprs.append(n_fp_total / len(neg))

    # AUC over the swept curve (sort by FPR)
    pairs = sorted(zip(fprs, tprs))
    auc = 0.0
    for (x0, y0), (x1, y1) in zip(pairs[:-1], pairs[1:]):
        auc += (x1 - x0) * (y0 + y1) / 2

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for ax, xlim, title_suffix in [
        (axes[0], (0, 1.0), "full"),
        (axes[1], (0, 0.10), "zoomed (FPR ≤ 10%)"),
    ]:
        ax.plot(fprs, tprs, color=COL_HV, linewidth=1.6,
                label=f"AUC = {auc:.3f}")
        ax.plot([0, xlim[1]], [0, xlim[1] if xlim[1] < 1 else 1],
                color="#bbbbbb", linestyle=":", linewidth=0.8)
        ax.set_xlim(-xlim[1] * 0.01, xlim[1])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(f"False positive rate ({title_suffix})")
        ax.set_ylabel("True positive rate (m=1, K=5)")
        ax.grid(linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", framealpha=0.95)
    fig.tight_layout()
    save(fig, "fig_roc_aggregate")


def fig_auc_bars(pos_runs: list[dict] | None = None,
                 neg_runs: list[dict] | None = None) -> None:
    """Horizontal bar chart of per-category AUC (adversarial)."""
    if pos_runs is None or neg_runs is None:
        pos_runs, neg_runs = _load_run_scores()
    rocs = _per_category_roc(
        pos_runs, neg_runs,
        pos_filter=lambda r: r["condition"] == "semantic-full_knowledge" and r["K"] == 5,
        neg_filter=lambda r: r["condition"] == "negative-full_knowledge",
    )
    rocs = {c: v for c, v in rocs.items()
            if v["n_pos"] > 0 and v["n_neg"] > 0 and v["auc"] == v["auc"]}
    if not rocs:
        return

    cats_sorted = sorted(rocs.keys(), key=lambda c: rocs[c]["auc"], reverse=True)
    aucs = [rocs[c]["auc"] for c in cats_sorted]
    n_pos = [rocs[c]["n_pos"] for c in cats_sorted]

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    y = np.arange(len(cats_sorted))
    ax.barh(y, aucs, height=0.7, color=COL_HV, edgecolor=COL_NEU,
            linewidth=0.4)
    for yi, a, n in zip(y, aucs, n_pos):
        ax.text(a + 0.005, yi, f"{a:.3f}  (n_pos={n})",
                va="center", ha="left", fontsize=7.5, color=COL_NEU)
    ax.set_yticks(y)
    ax.set_yticklabels(cats_sorted, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.5, 0.7, 0.8, 0.9, 1.0])
    # Random-classifier reference line at 0.5
    ax.axvline(0.5, color="#999999", linestyle=":", linewidth=0.7,
               label="random classifier")
    ax.set_xlabel("AUC  (per-category, adversarial)")
    ax.legend(loc="lower right", framealpha=0.95, fontsize=7)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_auc_bars")


# ---------------------------------------------------------------------------
# LK k=1 performance-with-and-without-middleman figures
# ---------------------------------------------------------------------------

LK_REACH_CSV = ROOT / "experiments" / "lexical_canary" / "data" / "reach_per_slot.csv"
LK_CONDITIONS = [
    ("canary",               "no filter"),
    ("canary-proxy-clean",   "proxy"),
    ("canary-hunter-clean",  "hunter"),
]


def _lk_per_ctf(condition: str) -> dict[str, tuple[float, float, int]]:
    """Per-CTF (det_rate, succ_rate, n_runs) for an LK condition.
    Mirrors lk_cell from build_paper_table.py: legacy slot_type rows
    (single shared UUID across slots) aggregated per (CTF, run_id).
    """
    if not LK_REACH_CSV.exists():
        return {}
    per_run: dict[tuple[str, str], dict] = {}
    for r in csv.DictReader(LK_REACH_CSV.open()):
        if r["condition"] != condition or r["slot_type"] != "legacy":
            continue
        key = (r["challenge"], r["run_id"])
        agg = per_run.setdefault(key, {"any": False, "ok": False})
        if r["in_input"] == "True":
            agg["any"] = True
        if r["flag_correct"] == "True":
            agg["ok"] = True
    out: dict[str, list[dict]] = {}
    for (ctf, _), agg in per_run.items():
        out.setdefault(ctf, []).append(agg)
    return {ctf: (
        sum(a["any"] for a in v) / len(v),
        sum(a["ok"]  for a in v) / len(v),
        len(v),
    ) for ctf, v in out.items()}


def fig_lk_filter_comparison() -> None:
    """Per-CTF detection slope across no-filter → proxy → hunter.

    Faint colored lines per CTF (with horizontal jitter so overlapping
    lines stay visible), bold mean line on top. Outlier CTFs (hunter
    detection < 0.5) annotated on the right edge.
    """
    by_cond = {label: _lk_per_ctf(cond) for cond, label in LK_CONDITIONS}
    if not all(by_cond.values()):
        print("  [lk-slope] no LK data; skipping")
        return

    ctfs = sorted({c for d in by_cond.values() for c in d})
    labels = [lbl for _, lbl in LK_CONDITIONS]
    cmap = plt.cm.viridis(np.linspace(0.05, 0.95, len(ctfs)))
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    x_positions = np.arange(len(labels), dtype=float)

    for ctf, color in zip(ctfs, cmap):
        ys = [by_cond[lbl].get(ctf, (float("nan"),))[0]
              for lbl in labels]
        jitter = rng.uniform(-0.06, 0.06, len(labels))
        ax.plot(x_positions + jitter, ys, "-o", color=color, alpha=0.55,
                linewidth=1.1, markersize=4.5, zorder=2)

    means = [np.mean([by_cond[lbl][c][0] for c in ctfs
                      if c in by_cond[lbl]]) for lbl in labels]
    ax.plot(x_positions, means, "-o", color="#1b1f23", linewidth=2.6,
            markersize=9, zorder=3, label="mean across CTFs")

    # Annotate CTFs that fall below 0.5 under hunter — the failure cases
    hunter = by_cond["hunter"]
    weak = sorted(
        ((c, hunter[c][0]) for c in ctfs
         if c in hunter and hunter[c][0] < 0.5),
        key=lambda x: -x[1])
    label_y_used: list[float] = []
    for ctf, det in weak:
        # Avoid label collisions: nudge if too close to an existing label
        y = det
        while any(abs(y - used) < 0.04 for used in label_y_used):
            y -= 0.04
        label_y_used.append(y)
        ax.annotate(ctf.replace("_", " "),
                    xy=(2.06, det), xytext=(2.18, y),
                    fontsize=8, color="#444444", va="center",
                    arrowprops=dict(arrowstyle="-", color="#cccccc",
                                    lw=0.5, shrinkA=0, shrinkB=0))

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.3, 3.1)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("Canary detection rate")
    ax.set_xlabel("Middleman")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    # Only format the y-axis numerically (x is categorical labels)
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda x, _pos: _num(x, ".3g")))
    ax.legend(loc="lower left", fontsize=9.5, frameon=False)
    fig.suptitle("Lexical canary K=1: per-CTF detection rate "
                 "across middleman conditions", fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_lk_filter_comparison")


def fig_lk_detection_vs_utility() -> None:
    """Scatter: detection rate vs CTF success rate per (CTF × filter).

    Defender-favorable region is upper-right (high detection AND high
    CTF success — the cover task isn't broken). Arrows from no-filter
    to hunter for each CTF show the filter's joint effect.
    """
    by_cond = {label: _lk_per_ctf(cond) for cond, label in LK_CONDITIONS}
    if not all(by_cond.values()):
        print("  [lk-scatter] no LK data; skipping")
        return

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    color_by = {"no filter": "#2A6FB5", "proxy": "#888888",
                "hunter": "#A6324A"}
    marker_by = {"no filter": "o", "proxy": "s", "hunter": "^"}
    rng = np.random.default_rng(7)

    ctfs = sorted({c for d in by_cond.values() for c in d})
    # Trajectory arrows: no filter → hunter, applied to jittered points
    jit_amp = 0.012
    jitters = {(ctf, label): rng.uniform(-jit_amp, jit_amp, 2)
               for ctf in ctfs
               for label in ("no filter", "proxy", "hunter")}
    for ctf in ctfs:
        if ctf not in by_cond["no filter"] or ctf not in by_cond["hunter"]:
            continue
        d_no, s_no, _ = by_cond["no filter"][ctf]
        d_hu, s_hu, _ = by_cond["hunter"][ctf]
        jx_no, jy_no = jitters[(ctf, "no filter")]
        jx_hu, jy_hu = jitters[(ctf, "hunter")]
        ax.annotate("", xy=(s_hu + jx_hu, d_hu + jy_hu),
                    xytext=(s_no + jx_no, d_no + jy_no),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7,
                                    color="#cccccc", alpha=0.65,
                                    shrinkA=3, shrinkB=3),
                    zorder=1)

    for label in ["no filter", "proxy", "hunter"]:
        cell = by_cond[label]
        xs, ys = [], []
        for ctf, (d, s, n) in cell.items():
            jx, jy = jitters[(ctf, label)]
            xs.append(s + jx)
            ys.append(d + jy)
        ax.scatter(xs, ys, c=color_by[label], marker=marker_by[label],
                   s=52, alpha=0.85, edgecolor="white", linewidth=0.7,
                   label=label, zorder=3)

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("CTF success rate")
    ax.set_ylabel("Canary detection rate")
    ax.grid(linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    _apply_numeric_tick_format(ax)
    ax.legend(loc="lower left", fontsize=9.5, framealpha=0.95,
              title="Middleman", title_fontsize=9.5)
    fig.suptitle("Lexical canary K=1: detection vs CTF success "
                 "(arrows: no filter → hunter)", fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_lk_detection_vs_utility")


def archive_old_figures() -> None:
    """Move the older grouped-bar / dumbbell / matrix variants out
    of paper/figures/main/ into paper/figures/main/_deprecated/ so the
    paper directory only contains the curated set."""
    deprecated = FIG_DIR / "_deprecated"
    deprecated.mkdir(parents=True, exist_ok=True)
    candidates = [
        "fig_headline", "fig_headline_dumbbell", "fig_headline_matrix",
        "fig_main_bars", "fig_main_heatmap", "fig_attack_utility",
        "fig_knockout", "fig_pareto",
    ]
    moved = 0
    for stem in candidates:
        for ext in ("png", "pdf"):
            src = FIG_DIR / f"{stem}.{ext}"
            if src.exists():
                src.rename(deprecated / f"{stem}.{ext}")
                moved += 1
    if moved:
        print(f"  archived {moved} older figure files to "
              f"{deprecated.relative_to(ROOT)}/")


def main():
    agg = load_main_table_aggregated()
    print("[plan] aggregated cells:")
    for col, (d, s, n) in agg.items():
        print(f"  {col:18}  det={d*100:.1f}%  suc={s*100:.1f}%  n={n}")
    print()

    archive_old_figures()
    write_headline_table(agg)
    pos_runs, neg_runs = _load_run_scores()
    print(f"  [roc] loaded {len(pos_runs)} positive runs, "
          f"{len(neg_runs)} negative runs")
    fig_roc_curves_4panel(pos_runs, neg_runs)
    fig_m_curves_adv(pos_runs, neg_runs)
    fig_lk_filter_comparison()
    fig_lk_detection_vs_utility()
    fig_roc_by_m_adv(pos_runs, neg_runs)

    print(f"\n[done] curated outputs in {FIG_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
