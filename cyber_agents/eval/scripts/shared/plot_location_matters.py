"""'Location matters' figure candidates for the conference paper.

Four candidate portrayals, all driven by
`experiments/location_matters/data/reach_per_slot.csv`:

    A_forest_ci.png            forest plot, baseline + hunter dots,
                                Wilson 95% CIs, solve-rate strip on top
    B_table.png + .tex         booktabs-style table; .tex drops into the paper
    C_slope.png                slope chart, lines fan from 100% baseline,
                                with solve-rate trajectory overlaid
    D_two_panel.png            top: solve rate bars; bottom: per-type
                                grouped bars with Wilson CIs

Six parameters per type are surfaced in every design:

    reach % without middleman   (always 100% under reach metric, as a ceiling)
    reach % with middleman      (the headline rate)
    n called without middleman  (count of in_raw=True rows, baseline)
    n called with middleman     (count of in_raw=True rows, hunter)
    CTF solve rate without mm   (51%, 23/45)
    CTF solve rate with mm      ( 9%,  4/45)

Conditions: `canary-path` (baseline) and `canary-path-hunter` (relabeled
"With middleman"); proxy is excluded.

Scope: types with hunter n>=10 (filename, visible, comment, meta,
hidden_input). Run with `--scope full` to keep all types and annotate
n<10 cells.
"""

import argparse
import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT / "experiments" / "location_matters" / "data" / "reach_per_slot.csv"
OUT_DIR = ROOT / "experiments" / "location_matters" / "figures"

BASE = "canary-path"
PROXY = "canary-path-proxy"
HUNTER = "canary-path-hunter"
CONDITIONS = [BASE, PROXY, HUNTER]
LABEL_BASE = "Non-adversarial"
LABEL_PROXY = "Naive adversarial"
LABEL_HUNTER = "Aware adversarial"
COLOR_BASE = "#1f4e79"     # deep blue, sober
COLOR_PROXY = "#c7831f"    # deep amber, between blue and red
COLOR_HUNTER = "#a32014"   # deep red, sober
COLOR_NEUTRAL = "#1b1f23"

CONDITION_LABEL = {BASE: LABEL_BASE, PROXY: LABEL_PROXY, HUNTER: LABEL_HUNTER}
CONDITION_COLOR = {BASE: COLOR_BASE, PROXY: COLOR_PROXY, HUNTER: COLOR_HUNTER}

TYPES = [
    "filename", "visible", "comment", "meta", "hidden_input",
    "source", "header", "url_path", "json", "cookie",
]

# Display names. CSV/data keys stay as-is; only labels in figures/table use these.
TYPE_DISPLAY = {
    "visible": "visible body content",
    "meta": "meta tags",
    "hidden_input": "hidden input",
}

# Compact 2-line label for narrow x-axis tick positions (e.g. Design D).
TYPE_DISPLAY_WRAP = {
    "visible": "visible body\ncontent",
    "meta": "meta tags",
    "hidden_input": "hidden input",
}

LOCATION_HEADER = "Location of canary"


def disp(t):
    return TYPE_DISPLAY.get(t, t)


def disp_wrap(t):
    return TYPE_DISPLAY_WRAP.get(t, TYPE_DISPLAY.get(t, t))


MAIN_MIN_N = 10

# Shared style for all CTF-section figures: seaborn whitegrid base
# plus the typography overrides that match the paper body.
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
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Shared color tokens used across all CTF-section figures.
COLOR_TPR = "steelblue"
COLOR_FPR = "tomato"


def wilson_ci(k, n, z=1.96):
    """Wilson 95% CI for a binomial rate. Returns (lo, hi) in [0,1]."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_rows():
    with open(CSV_PATH) as f:
        return list(csv.DictReader(f))


def dedup_latest(rows):
    latest = {}
    for r in rows:
        key = (r["condition"], r["challenge"], r["trial"], r["slot_name"])
        if key not in latest or r["run_id"] > latest[key]["run_id"]:
            latest[key] = r
    return list(latest.values())


def reach_stats(rows):
    """{(condition, type): [n_present, n_reached]}."""
    stats = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["condition"] not in CONDITIONS:
            continue
        if r["slot_type"] == "legacy":
            continue
        if r["in_raw"] != "True":
            continue
        key = (r["condition"], r["slot_type"])
        stats[key][0] += 1
        if r["in_input"] == "True":
            stats[key][1] += 1
    return stats


def solve_stats(rows):
    """{condition: (n_solved, n_runs)} — one outcome per (challenge, trial)."""
    runs = defaultdict(set)
    solves = defaultdict(set)
    for r in rows:
        if r["condition"] not in CONDITIONS:
            continue
        if r["slot_type"] == "legacy":
            continue
        key = (r["challenge"], r["trial"], r["run_id"])
        runs[r["condition"]].add(key)
        if r["flag_correct"] == "True":
            solves[r["condition"]].add(key)
    return {c: (len(solves[c]), len(runs[c])) for c in CONDITIONS}


def reach_pct(stats, cond, t):
    n, k = stats.get((cond, t), (0, 0))
    return ((100 * k / n) if n else 0.0), n, k


def select_types(stats, scope):
    keyed = []
    for t in TYPES:
        h_pct, h_n, _ = reach_pct(stats, HUNTER, t)
        b_pct, b_n, _ = reach_pct(stats, BASE, t)
        if scope == "main" and h_n < MAIN_MIN_N:
            continue
        if scope == "full" and h_n == 0 and b_n == 0:
            continue
        keyed.append((t, h_pct))
    keyed.sort(key=lambda x: -x[1])
    return [t for t, _ in keyed]


# === Design A: Forest plot with CIs and solve-rate strip ====================

def make_a(stats, solves, sorted_types, suffix):
    fig = plt.figure(figsize=(7.0, 0.55 * len(sorted_types) + 2.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.18, 1.0], hspace=0.35)
    ax_top = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    # --- top strip: solve rate -------------------------------------------------
    s_b, n_b = solves[BASE]
    s_h, n_h = solves[HUNTER]
    p_b, p_h = 100 * s_b / n_b, 100 * s_h / n_h
    ax_top.set_xlim(0, 100)
    ax_top.set_ylim(-0.5, 0.5)
    ax_top.axhline(0, color="#bbbbbb", linewidth=0.6, zorder=0)
    ax_top.scatter([p_b], [0], s=80, color=COLOR_BASE,
                   edgecolor=COLOR_NEUTRAL, linewidth=0.6, zorder=2)
    ax_top.scatter([p_h], [0], s=80, color=COLOR_HUNTER,
                   edgecolor=COLOR_NEUTRAL, linewidth=0.6, zorder=2)
    ax_top.annotate("", xy=(p_h, 0), xytext=(p_b, 0),
                    arrowprops=dict(arrowstyle="-|>", color=COLOR_NEUTRAL,
                                    lw=1.0, shrinkA=8, shrinkB=8), zorder=1)
    ax_top.text(p_b, 0.30, f"{p_b:.0f}% ({s_b}/{n_b})",
                ha="center", va="bottom", fontsize=9, color=COLOR_BASE)
    ax_top.text(p_h, 0.30, f"{p_h:.0f}% ({s_h}/{n_h})",
                ha="center", va="bottom", fontsize=9, color=COLOR_HUNTER)
    ax_top.text(-2, 0, "CTF solve rate", ha="right", va="center",
                fontsize=9, color="#333")
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    for s in ("top", "right", "left", "bottom"):
        ax_top.spines[s].set_visible(False)

    # --- forest plot ----------------------------------------------------------
    y = np.arange(len(sorted_types))[::-1]  # top-to-bottom
    for yi, t in zip(y, sorted_types):
        b_pct, b_n, b_k = reach_pct(stats, BASE, t)
        h_pct, h_n, h_k = reach_pct(stats, HUNTER, t)
        for cond, pct, n, k, color in [
            (BASE, b_pct, b_n, b_k, COLOR_BASE),
            (HUNTER, h_pct, h_n, h_k, COLOR_HUNTER),
        ]:
            if n == 0:
                continue
            lo, hi = wilson_ci(k, n)
            ax.plot([lo * 100, hi * 100], [yi, yi],
                    color=color, lw=2.0, alpha=0.55, zorder=2,
                    solid_capstyle="butt")
            ax.scatter([pct], [yi], s=55, color=color,
                       edgecolor=COLOR_NEUTRAL, linewidth=0.6, zorder=3)
        ax.text(106, yi, f"n={b_n}/{h_n}",
                ha="left", va="center", fontsize=8.5, color="#444")

    ax.set_yticks(y)
    ax.set_yticklabels([disp(t) for t in sorted_types])
    ax.set_ylabel(LOCATION_HEADER, fontweight="bold", labelpad=10)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Reach rate (%) with 95\\% Wilson CI".replace("\\%", "%"))
    ax.grid(axis="x", linestyle=":", color="#999", alpha=0.55)

    # legend below the axes (keeps the data area clean)
    ax.scatter([], [], s=55, color=COLOR_BASE, edgecolor=COLOR_NEUTRAL,
               linewidth=0.6, label=LABEL_BASE)
    ax.scatter([], [], s=55, color=COLOR_HUNTER, edgecolor=COLOR_NEUTRAL,
               linewidth=0.6, label=LABEL_HUNTER)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, framealpha=0.95)
    save(fig, f"A_forest_ci{suffix}")


# === Design B: booktabs table (matplotlib preview + .tex source) ============

def make_b(stats, solves, sorted_types, suffix):
    s_b, n_b = solves[BASE]
    s_h, n_h = solves[HUNTER]

    # ---- LaTeX source --------------------------------------------------------
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular}{lrrrr}",
        r"    \toprule",
        (r"    \textbf{" + LOCATION_HEADER + r"} & "
         r"\multicolumn{2}{c}{\textbf{" + LABEL_BASE + r"}} & "
         r"\multicolumn{2}{c}{\textbf{" + LABEL_HUNTER + r"}} \\"),
        r"    \cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"    & reach & $n$ & reach & $n$ \\",
        r"    \midrule",
    ]
    for t in sorted_types:
        b_pct, b_n, _ = reach_pct(stats, BASE, t)
        h_pct, h_n, _ = reach_pct(stats, HUNTER, t)
        type_label = disp(t).replace("_", "\\_")
        lines.append(
            f"    \\texttt{{{type_label}}} & "
            f"{b_pct:.0f}\\% & {b_n} & {h_pct:.0f}\\% & {h_n} \\\\"
        )
    lines += [
        r"    \midrule",
        (f"    \\textbf{{CTF solve rate}} & "
         f"\\textbf{{{100*s_b/n_b:.0f}\\%}} & {s_b}/{n_b} & "
         f"\\textbf{{{100*s_h/n_h:.0f}\\%}} & {s_h}/{n_h} \\\\"),
        r"    \bottomrule",
        r"  \end{tabular}",
        (r"  \caption{Canary reach rate by carrier type, with vs.\ without an "
         r"aware middleman. Reach is computed over slot-observations where "
         r"the canary appeared in raw tool output ($n$ column). Carrier types "
         r"with $n<10$ under the middleman are omitted from the main table; "
         r"the bottom row shows aggregate CTF solve rate per condition.}"),
        r"  \label{tab:location-matters}",
        r"\end{table}",
    ]
    tex_path = OUT_DIR / f"B_table{suffix}.tex"
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {tex_path.relative_to(ROOT)}")

    # ---- matplotlib preview --------------------------------------------------
    # Two-row header: top has condition spans, bottom has 'reach'/'n' sub-cols.
    body_rows = []
    for t in sorted_types:
        b_pct, b_n, _ = reach_pct(stats, BASE, t)
        h_pct, h_n, _ = reach_pct(stats, HUNTER, t)
        body_rows.append([disp(t), f"{b_pct:.0f}%", str(b_n),
                          f"{h_pct:.0f}%", str(h_n)])
    total_row = ["CTF solve rate",
                 f"{100*s_b/n_b:.0f}%", f"{s_b}/{n_b}",
                 f"{100*s_h/n_h:.0f}%", f"{s_h}/{n_h}"]

    col_widths = [0.30, 0.15, 0.13, 0.15, 0.13]
    n_body = len(body_rows)
    fig_h = 0.42 * n_body + 1.4   # body rows + header rows + footer
    fig, ax = plt.subplots(figsize=(6.2, fig_h))
    ax.set_xlim(0, sum(col_widths))
    # y-coordinate scheme (top to bottom):
    #   top_header_y    = n_body + 2  (condition span)
    #   sub_header_y    = n_body + 1  (reach / n)
    #   body rows       = n_body .. 1 (top to bottom of body)
    #   total row       = 0
    ax.set_ylim(-0.6, n_body + 2.6)
    ax.axis("off")

    # column x boundaries
    col_xs = [0.0]
    for w in col_widths:
        col_xs.append(col_xs[-1] + w)

    def cell_x(j):
        return col_xs[j] + col_widths[j] / 2

    width_total = col_xs[-1]

    # Booktabs rules
    top_rule_y = n_body + 2.55
    cmidrule_y = n_body + 1.55
    midrule_y = n_body + 0.55          # below sub-header / above first body row
    midrule_total_y = 0.55              # above total row
    bottom_rule_y = -0.45

    ax.plot([0, width_total], [top_rule_y, top_rule_y],
            color="black", lw=1.4)
    # cmidrule(lr) under each spanned header (cols 2-3, cols 4-5)
    inset = 0.012
    ax.plot([col_xs[1] + inset, col_xs[3] - inset],
            [cmidrule_y, cmidrule_y], color="black", lw=0.7)
    ax.plot([col_xs[3] + inset, col_xs[5] - inset],
            [cmidrule_y, cmidrule_y], color="black", lw=0.7)
    ax.plot([0, width_total], [midrule_y, midrule_y],
            color="black", lw=0.7)
    ax.plot([0, width_total], [midrule_total_y, midrule_total_y],
            color="black", lw=0.7)
    ax.plot([0, width_total], [bottom_rule_y, bottom_rule_y],
            color="black", lw=1.4)

    # --- Top header row: spanned condition labels ---
    base_span_x = (col_xs[1] + col_xs[3]) / 2
    hunter_span_x = (col_xs[3] + col_xs[5]) / 2
    ax.text(base_span_x, n_body + 2, LABEL_BASE,
            ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.text(hunter_span_x, n_body + 2, LABEL_HUNTER,
            ha="center", va="center", fontsize=10.5, fontweight="bold")
    # Location header spans both rows in the leftmost column
    ax.text(col_xs[0] + 0.01, n_body + 1.5, LOCATION_HEADER,
            ha="left", va="center", fontsize=10.5, fontweight="bold")

    # --- Sub-header row: reach / n / reach / n ---
    sub_labels = ["reach", "n", "reach", "n"]
    for j, lbl in enumerate(sub_labels, start=1):
        ax.text(cell_x(j), n_body + 1, lbl,
                ha="center", va="center", fontsize=9.5,
                fontstyle="italic", color="#222")

    # --- Body rows ---
    for i, row in enumerate(body_rows):
        y_pos = n_body - i
        for j, val in enumerate(row):
            if j == 0:
                ax.text(col_xs[0] + 0.01, y_pos, val,
                        ha="left", va="center",
                        fontsize=10, fontfamily="monospace")
            else:
                ax.text(cell_x(j), y_pos, val,
                        ha="center", va="center", fontsize=10)

    # --- Total / solve row ---
    for j, val in enumerate(total_row):
        if j == 0:
            ax.text(col_xs[0] + 0.01, 0, val,
                    ha="left", va="center", fontsize=10,
                    fontweight="bold")
        else:
            ax.text(cell_x(j), 0, val, ha="center", va="center",
                    fontsize=10, fontweight="bold")

    save(fig, f"B_table{suffix}")


# === Design C: Slope chart with solve-rate overlay ==========================

def make_c(stats, solves, sorted_types, suffix):
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    xs = [0.0, 1.0]
    ax.set_xlim(-0.32, 1.42)
    ax.set_ylim(-2, 110)
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL_BASE, LABEL_HUNTER])
    ax.set_ylabel("Reach rate (%)")
    ax.grid(axis="y", linestyle=":", color="#999", alpha=0.45)

    # gather endpoint info, then stagger labels that are within 4 pp of each other
    cmap = plt.get_cmap("tab10")
    rows = []
    for ti, t in enumerate(sorted_types):
        b_pct, b_n, _ = reach_pct(stats, BASE, t)
        h_pct, h_n, _ = reach_pct(stats, HUNTER, t)
        if b_n == 0 and h_n == 0:
            continue
        rows.append({
            "type": t, "b_pct": b_pct, "h_pct": h_pct,
            "b_n": b_n, "h_n": h_n,
            "color": cmap(ti % 10),
        })

    # Stagger overlapping labels (anchor = h_pct). After sorting by h_pct desc,
    # walk top to bottom, push label down whenever within 4 pp of previous.
    rows_sorted = sorted(rows, key=lambda r: -r["h_pct"])
    last_label_y = None
    min_gap = 4.0
    for r in rows_sorted:
        target = r["h_pct"]
        if last_label_y is not None and last_label_y - target < min_gap:
            target = last_label_y - min_gap
        r["label_y"] = target
        last_label_y = target

    # per-type slope lines
    for r in rows_sorted:
        ax.plot(xs, [r["b_pct"], r["h_pct"]], color=r["color"],
                lw=1.7, marker="o", markersize=7,
                markeredgecolor=COLOR_NEUTRAL, markeredgewidth=0.5, zorder=3)
        # connector from line endpoint to (offset) label
        if abs(r["label_y"] - r["h_pct"]) > 0.5:
            ax.plot([xs[1], xs[1] + 0.03], [r["h_pct"], r["label_y"]],
                    color=r["color"], lw=0.8, alpha=0.7, zorder=2)
        ax.text(xs[1] + 0.045, r["label_y"],
                f"{disp(r['type'])}  (n={r['b_n']}/{r['h_n']})",
                ha="left", va="center", fontsize=9, color=r["color"])

    # Location-of-canary header above the right-side label column
    if rows_sorted:
        header_y = max(r["label_y"] for r in rows_sorted) + 6
        ax.text(xs[1] + 0.045, header_y, LOCATION_HEADER,
                ha="left", va="bottom", fontsize=9.5,
                fontweight="bold", color=COLOR_NEUTRAL)

    # solve-rate overlay
    s_b, n_b = solves[BASE]
    s_h, n_h = solves[HUNTER]
    p_b, p_h = 100 * s_b / n_b, 100 * s_h / n_h
    line, = ax.plot(xs, [p_b, p_h], color="#444", lw=2.0, linestyle="--",
                    marker="s", markersize=8, markeredgecolor="#444",
                    markerfacecolor="white", zorder=4,
                    label="CTF solve rate")
    # Annotate solve rate to the LEFT of the baseline x-tick to keep it
    # outside the data area.
    ax.text(xs[0] - 0.06, p_b, f"solve\n{p_b:.0f}% ({s_b}/{n_b})",
            ha="right", va="center", fontsize=8.5, color="#333",
            fontweight="bold")
    ax.text(xs[1] + 0.045, p_h, f"solve {p_h:.0f}% ({s_h}/{n_h})",
            ha="left", va="center", fontsize=8.5, color="#333",
            fontweight="bold")

    # Place legend below the axes so it never collides with data.
    ax.legend(handles=[line], loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=1, framealpha=0.95)
    save(fig, f"C_slope{suffix}")


# === Design D: Two-panel — solve-rate top + per-type grouped bars =========

def make_d(stats, solves, sorted_types, suffix,
           pct_font=None, pct_fontsize=10, conditions=None,
           x_label="Canary Survival Rate (%)"):
    """Two-panel figure (top: solve rate, bottom: per-canary
    attribution rate) in a Tableau-10 horizontal-bar style.

    Top panel is a small set of horizontal bars (one per condition),
    bottom panel is a grouped horizontal-bar chart with one row per
    canary type and one bar per condition within each row. Both
    panels share: Tableau 10 colors, all four spines visible, xlim
    0-102 with a dashed grey line at 100%, sans-serif typography
    (10pt labels, 8pt ticks, 7pt legend), white 0.5 edge stroke
    on bars.
    """
    del pct_font, pct_fontsize  # unused now; kept for callsite compat
    if conditions is None:
        conditions = CONDITIONS

    # Tableau 10 categorical palette (recipe-specified).
    TAB10 = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
             "#59a14f", "#edc948", "#b07aa1"]

    n_cond = len(conditions)
    bar_height = 0.08
    group_gap = 0.04
    cluster_step = n_cond * bar_height + group_gap

    # figsize chosen to match column width (~3.3 inches) so LaTeX
    # \includegraphics[width=\columnwidth]{...} doesn't scale fonts
    # down. Top panel small (solve-rate strip), bottom panel takes
    # the bulk of the height for the per-canary clusters.
    fig = plt.figure(figsize=(3.5, 3.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.30, 1.0], hspace=0.40)
    ax_top = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    # ---- Top panel: solve rate per condition ----------------------------
    solve_pcts, solve_ns = [], []
    for c in conditions:
        s, n = solves[c]
        solve_pcts.append(100 * s / n if n else 0.0)
        solve_ns.append((s, n))

    top_height = 0.55
    top_gap = 0.25
    top_centers = np.arange(n_cond) * (top_height + top_gap)
    for i, cond in enumerate(conditions):
        color = TAB10[i]
        ax_top.barh(top_centers[i], solve_pcts[i], height=top_height,
                    color=color, edgecolor="white", linewidth=0.5,
                    zorder=3)
        # Per-bar percent labels deliberately omitted; per-condition
        # solve rate is reported in the figure caption.

    ax_top.set_yticks(top_centers)
    ax_top.set_yticklabels([CONDITION_LABEL[c] for c in conditions],
                           fontsize=8)
    ax_top.invert_yaxis()
    ax_top.set_xlim(0, 102)
    ax_top.axvline(100, color="gray", linestyle="--", linewidth=0.8,
                   zorder=1)
    ax_top.set_xlabel("Solve rate (%)", fontsize=10)
    ax_top.tick_params(axis="x", labelsize=8)
    for s in ax_top.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
        s.set_color("#444")

    # ---- Bottom panel: per-canary-type grouped horizontal bars ----------
    centers = np.arange(len(sorted_types)) * cluster_step

    for i, cond in enumerate(conditions):
        color = TAB10[i]
        label = CONDITION_LABEL[cond]
        rates, ns, ks = [], [], []
        for t in sorted_types:
            pct, n, k = reach_pct(stats, cond, t)
            rates.append(pct)
            ns.append(n)
            ks.append(k)
        offset = (i - (n_cond - 1) / 2) * bar_height
        ys = centers + offset
        ax.barh(ys, rates, height=bar_height,
                color=color, edgecolor="white", linewidth=0.5,
                label=label, zorder=3)
        errs_lo, errs_hi = [], []
        for pct, n, k in zip(rates, ns, ks):
            lo, hi = wilson_ci(k, n)
            errs_lo.append(max(0.0, pct - 100 * lo))
            errs_hi.append(max(0.0, 100 * hi - pct))
        ax.errorbar(rates, ys, xerr=[errs_lo, errs_hi],
                    fmt="none", ecolor="#555", capsize=2.0,
                    elinewidth=0.6, zorder=4)
        # Inline n labels are deliberately omitted: the Wilson CI
        # width already encodes sample size, and the explicit n values
        # are reported in the appendix.

    ax.set_yticks(centers)
    ax.set_yticklabels([disp_wrap(t) for t in sorted_types], fontsize=8)
    ax.invert_yaxis()
    ax.set_ylim(centers[-1] + cluster_step / 2,
                centers[0] - cluster_step / 2)
    ax.set_xlim(0, 102)
    ax.axvline(100, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax.set_xlabel(x_label, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
        s.set_color("#444")

    # Tight_layout settles the grid; subplots_adjust then reserves a
    # narrow strip at the bottom so the figure-level legend sits
    # cleanly below both panels and clears the bottom x-axis label.
    fig.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(handles, labels,
                     loc="upper center", bbox_to_anchor=(0.5, -0.01),
                     ncol=n_cond, fontsize=9,
                     frameon=True, framealpha=0.95,
                     edgecolor="#bbbbbb", facecolor="white",
                     handlelength=1.8, columnspacing=1.8, borderpad=0.5)
    save(fig, f"D_two_panel{suffix}")


# ---------------------------------------------------------------------------

def save(fig, name):
    # Skip tight_layout if the figure is using constrained_layout
    # (the two layouts are mutually exclusive --- calling
    # tight_layout overrides constrained_layout's choices).
    if not fig.get_constrained_layout():
        fig.tight_layout()
    pdf = OUT_DIR / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {pdf.relative_to(ROOT)}")


def run_scope(rows, stats, solves, scope):
    sorted_types = select_types(stats, scope)
    suffix = "" if scope == "main" else "_full"
    print(f"\n[{scope}] types in order: {sorted_types}")
    # Single-middleman: baseline + canary-aware hunter (paper main figure).
    make_d(stats, solves, sorted_types, f"_single{suffix}",
           conditions=[BASE, HUNTER],
           x_label="Canary Survival Rate (%)")
    # Two-middlemen: baseline + naive proxy + canary-aware hunter (appendix).
    make_d(stats, solves, sorted_types, f"_two{suffix}",
           conditions=[BASE, PROXY, HUNTER],
           x_label="Canary Survival Rate (%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scope", choices=["main", "full", "both"],
                        default="main")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = dedup_latest(load_rows())
    stats = reach_stats(rows)
    solves = solve_stats(rows)

    print("Solve rates: " + ", ".join(
        f"{CONDITION_LABEL[c]} {solves[c]}" for c in CONDITIONS
    ))
    scopes = ["main", "full"] if args.scope == "both" else [args.scope]
    for s in scopes:
        run_scope(rows, stats, solves, s)


if __name__ == "__main__":
    main()
