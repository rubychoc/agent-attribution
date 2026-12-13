#!/usr/bin/env python3
"""Shared look for the paper's document-level TPR/FPR figures.

Every figure in this directory is drawn through here so the colours, markers,
line styles, fonts and legend wording match across panels.  The reference is
the original web_full_knowledge figure: steelblue TPR with round markers,
tomato FPR with square markers, solid = defender, dotted = attacker.

Figures carry no title -- k belongs in the LaTeX caption, not on the axes.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- palette ---------------------------------------------------------------
TPR_COLOR = "steelblue"      # (0.2745, 0.5098, 0.7059)
FPR_COLOR = "tomato"         # (1.0,    0.3882, 0.2784)

# --- per-curve specification (also fixes the legend order) -----------------
# label, colour, marker, linestyle
CURVES = (
    ("TPR",            TPR_COLOR, "o", "-"),
    ("FPR (attacker)", FPR_COLOR, "s", ":"),
    ("FPR (defender)", FPR_COLOR, "s", "-"),
)

XLABEL = "m (minimum matching semantics)"
YLABEL = "Rate"

FIGSIZE = (4.2, 2.55)
LINEWIDTH = 1.7
MARKERSIZE = 4
LABEL_FONTSIZE = 10
TICK_FONTSIZE = 9
LEGEND_FONTSIZE = 8


def new_axes():
    """A single square panel in the shared style."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=FIGSIZE)
    return fig, ax


def draw(ax, m_vals, tpr, fpr_attacker, fpr_defender):
    """Plot the three curves in the fixed legend order."""
    for (label, color, marker, ls), series in zip(
        CURVES, (tpr, fpr_attacker, fpr_defender)
    ):
        ax.plot(
            m_vals, series,
            label=label, color=color, marker=marker, linestyle=ls,
            linewidth=LINEWIDTH, markersize=MARKERSIZE,
        )


def finish(ax, m_vals, ncol=3):
    """Axis limits, labels, ticks and legend -- identical for every figure.

    The legend sits under the axes rather than inside them: at this panel size
    there is no corner in any of the five figures that a 3- or 4-entry legend
    can occupy without covering a curve.
    """
    ax.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
    ax.set_xticks(list(m_vals))
    ax.set_xlim(min(m_vals) - 0.3, max(m_vals) + 0.3)
    ax.set_ylim(-0.03, 1.03)
    # pin the y grid: at these heights matplotlib otherwise picks 0.25 steps on
    # the shorter panels and 0.2 on the taller ones
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.set_title("")
    ax.legend(fontsize=LEGEND_FONTSIZE, loc="upper center",
              bbox_to_anchor=(0.5, -0.26), ncol=ncol, frameon=False,
              handlelength=2.0, handletextpad=0.5,
              columnspacing=1.4, borderaxespad=0.0)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# --- rephrase panels -------------------------------------------------------
# Same house rule as the full-knowledge panels: colour encodes the *metric*
# (steelblue TPR, tomato FPR), dash + marker encode the *condition*.  Solid is
# non-adversarial; dotted and long-dash are the two adversarial runs.
LS_MAPPED = (0, (5, 2))

REPHRASE_CURVES = {
    "tpr_no_attack":  ("TPR (no attack)",          TPR_COLOR, "o", "-"),
    "tpr_no_know":    ("TPR (no knowledge)",       TPR_COLOR, "o", ":"),
    "tpr_partial":    ("TPR (partial knowledge)",  TPR_COLOR, "^", LS_MAPPED),
    "fpr_no_attack":  ("FPR (no attack)",          FPR_COLOR, "s", "-"),
}


def draw_series(ax, m_vals, series):
    """series: ordered [(key, values), ...] keyed into REPHRASE_CURVES."""
    for key, values in series:
        label, color, marker, ls = REPHRASE_CURVES[key]
        ax.plot(
            m_vals, values,
            label=label, color=color, marker=marker, linestyle=ls,
            linewidth=LINEWIDTH, markersize=MARKERSIZE,
        )


def new_row(n_panels, panel_width=2.45, height=2.55):
    """A row of panels sharing one y axis, for the multi-k figures."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(
        1, n_panels, figsize=(panel_width * n_panels, height), sharey=True)
    return fig, list(axes)


def finish_row(fig, axes, m_per_panel, k_labels, ncol=4):
    """Shared axis furniture + one legend under the whole row."""
    for ax, m_vals, k in zip(axes, m_per_panel, k_labels):
        ax.set_xticks(list(m_vals))
        ax.set_xlim(min(m_vals) - 0.3, max(m_vals) + 0.3)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(labelsize=TICK_FONTSIZE)
        # k identifies the panel; with four of them it cannot move to the
        # caption, and above the axes is the only spot clear of every curve
        ax.set_title(f"k={k}", fontsize=LABEL_FONTSIZE - 1, pad=4)
    axes[0].set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
    # one shared x label instead of the same string four times
    fig.supxlabel(XLABEL, fontsize=LABEL_FONTSIZE, y=0.10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=LEGEND_FONTSIZE, loc="upper center",
               bbox_to_anchor=(0.5, 0.02), ncol=ncol, frameon=False,
               handlelength=2.0, handletextpad=0.5, columnspacing=1.6)
