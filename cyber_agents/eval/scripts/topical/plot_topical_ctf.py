#!/usr/bin/env python3
"""Figures for the topical CTF experiment.

  fig_ctf_knowledge   detection vs m, one panel per k, one line per adversary.
                      Colour is the adversary, marker and dash pattern repeat it
                      so the three are separable without colour.
  fig_ctf_asymmetry   defender vs full-knowledge attacker, TPR and FPR vs m.
                      Colour is the party, line style is the metric.
  fig_ctf_utility     agent solve rate, the cost side of the trade-off.

  --paper-k K         additionally emit the single-panel versions that go
                      into the paper's three-domain figures, sized to sit
                      beside the web and communication domain panels.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLEAN, NOKNOW, PARTIAL = "#1f6fb4", "#d55e00", "#4d4d4d"
DEFENDER, ATTACKER = "#1f6fb4", "#d55e00"
# The paper's three-domain panels sit side by side, so the cyber one has to
# match the web and communication ones rather than the rest of this file:
# steelblue for TPR, tomato for FPR, solid for the vendor, dotted for the
# attacker, on a square axes the same size as theirs.
PAPER_TPR, PAPER_FPR, PAPER_GRID = "#4682b4", "#ff6347", "#cccccc"
PAPER_SIZE = (4.9, 4.9)
ARMS = [("semantic", "no adversary", CLEAN, "-", "o"),
        ("semantic-no_knowledge", "no knowledge", NOKNOW, "--", "s"),
        ("semantic-partial_knowledge", "partial knowledge", PARTIAL, ":", "^")]


def load(d, k, cond):
    p = d / f"k{k}_{cond}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("eval/experiments/topical_ctf"))
    ap.add_argument("--out", type=Path, default=Path("eval/experiments/topical_ctf/figures"))
    ap.add_argument("--paper-k", type=int, nargs=2, default=None,
                    metavar=("K_FULLKNOWLEDGE", "K_REPHRASE"),
                    help="k for each single-panel paper figure")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ks = sorted({int(p.stem.split("_")[0][1:]) for p in args.results.glob("k*_*.json")})

    # --- detection vs m, per k, per adversary ---
    fig, axes = plt.subplots(1, len(ks), figsize=(3.6 * len(ks), 3.4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        for cond, lab, c, ls, mk in ARMS:
            r = load(args.results, k, cond)
            if not r:
                continue
            ms = sorted(int(m) for m in r["by_m"])
            ax.plot(ms, [r["by_m"][str(m)]["tpr_defender"] for m in ms],
                    color=c, linestyle=ls, marker=mk, markersize=5, linewidth=2, label=lab)
        # The single FPR we have: unmarked sessions against the defender's rule.
        # There is only one because the negatives were never passed through a
        # middleman, so it is shared by all three arms rather than one per arm.
        base = load(args.results, k, "semantic")
        ax.plot(ms, [base["by_m"][str(m)]["fpr_defender"] for m in ms],
                color="#b03060", linestyle="-.", marker="v", markersize=4,
                linewidth=1.6, label="FPR (unmarked sessions)")
        ax.set_title(f"k={k}  (n={r['n_runs']}/arm)")
        ax.set_xlabel("m"); ax.set_xticks(ms); ax.set_ylim(-0.03, 1.03)
        ax.grid(True, linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    axes[0][0].set_ylabel("Attribution rate")
    axes[0][0].legend(fontsize=8, framealpha=0.9)
    fig.tight_layout(); fig.savefig(args.out / "fig_ctf_knowledge.pdf", bbox_inches="tight")
    fig.savefig(args.out / "fig_ctf_knowledge.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # --- defender vs attacker ---
    # One TPR curve, not two. The true-positive event is "the marked session is
    # flagged"; both parties flag it. What separates them is the rest of the
    # corpus, so the figure carries a shared TPR and two FPR curves.
    fig, axes = plt.subplots(1, len(ks), figsize=(3.6 * len(ks), 3.4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        r = load(args.results, k, "semantic")
        ms = sorted(int(m) for m in r["by_m"])
        ax.plot(ms, [r["by_m"][str(m)]["tpr_defender"] for m in ms], color="#1f6fb4",
                linestyle="-", marker="o", markersize=5, linewidth=2, label="TPR")
        ax.plot(ms, [r["by_m"][str(m)]["fpr_defender"] for m in ms], color="#1f6fb4",
                linestyle=":", marker="o", markersize=5, linewidth=2,
                markerfacecolor="white", markeredgewidth=1.4, label="FPR (defender)")
        ax.plot(ms, [r["by_m"][str(m)]["fpr_attacker"] for m in ms], color="#d55e00",
                linestyle="--", marker="s", markersize=5, linewidth=2,
                markerfacecolor="white", markeredgewidth=1.4, label="FPR (attacker)")
        ax.set_title(f"k={k}"); ax.set_xlabel("m"); ax.set_xticks(ms)
        ax.set_ylim(-0.03, 1.03); ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("Rate"); axes[0][0].legend(fontsize=8, framealpha=0.9)
    fig.tight_layout(); fig.savefig(args.out / "fig_ctf_asymmetry.pdf", bbox_inches="tight")
    fig.savefig(args.out / "fig_ctf_asymmetry.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # --- utility: the cost side ---
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    w = 0.26
    for i, (cond, lab, c, _, _) in enumerate(ARMS):
        vals = [(load(args.results, k, cond) or {}).get("solve_rate", 0) for k in ks]
        ax.bar([x + (i - 1) * w for x in range(len(ks))], vals, w, label=lab, color=c)
    base = json.loads((args.results / "baseline_solve.json").read_text())["solve_rate"] \
        if (args.results / "baseline_solve.json").exists() else None
    if base is not None:
        ax.axhline(base, color="#666666", linestyle="--", linewidth=1.5,
                   label=f"no canary ({base:.2f})")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylabel("CTF solve rate"); ax.set_ylim(0, 0.65)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4); ax.set_axisbelow(True)
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout(); fig.savefig(args.out / "fig_ctf_utility.pdf", bbox_inches="tight")
    fig.savefig(args.out / "fig_ctf_utility.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    if args.paper_k is not None:
        paper_panels(args.results, args.out, *args.paper_k)
    print(f"wrote figures to {args.out}")


def paper_panels(results, out, k_fk, k_re):
    """Single-k panels for the paper's three-domain figures.

    Square-ish rather than wide: each sits at 0.32\\textwidth next to the web
    and communication panels, which are square. k differs between the two
    because the paper's other domains use different k in the two figures.
    """
    # Count-test adversary. ONE TPR curve, not two. The vendor flags a session
    # when |F n K| >= m and the attacker, lacking K, when |F| >= m; the first
    # implies the second, so the attacker catches 100% of what the vendor
    # attributes at every m. A second TPR curve would either be identical by
    # construction or be measuring a different denominator. The whole of the
    # asymmetry is in the false positives.
    r = load(results, k_fk, "semantic")
    ms = sorted(int(m) for m in r["by_m"])
    g = lambda f: [r["by_m"][str(m)][f] for m in ms]
    fig, ax = plt.subplots(figsize=PAPER_SIZE)
    for series, colour, style, marker, label in [
        ("tpr_defender", PAPER_TPR, "-", "o", "TPR (both parties)"),
        ("fpr_defender", PAPER_FPR, "-", "s", "FPR (defender)"),
        ("fpr_attacker", PAPER_FPR, ":", "s", "FPR (attacker)"),
    ]:
        ax.plot(ms, g(series), color=colour, linestyle=style, marker=marker,
                markersize=5, linewidth=2, label=label)
    _finish(ax, k_fk, ms)
    fig.tight_layout()
    _save(fig, out, "fig_ctf_fullknowledge")
    print(f"  paper panel: fig_ctf_fullknowledge (count test, k={k_fk})")

    # Rephrasing adversary: before and after. Only one FPR curve, because the
    # negatives were never passed through a middleman.
    clean = load(results, k_re, "semantic")
    reph = load(results, k_re, "semantic-no_knowledge")
    ms = sorted(int(m) for m in clean["by_m"])
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    ax.plot(ms, [clean["by_m"][str(m)]["tpr_defender"] for m in ms], color=DEFENDER,
            linestyle="-", marker="o", markersize=5, linewidth=2, label="TPR (clean)")
    ax.plot(ms, [reph["by_m"][str(m)]["tpr_defender"] for m in ms], color=DEFENDER,
            linestyle=":", marker="o", markersize=5, linewidth=2,
            markerfacecolor="white", markeredgewidth=1.4, label="TPR (rephrased)")
    ax.plot(ms, [clean["by_m"][str(m)]["fpr_defender"] for m in ms], color="#b03060",
            linestyle="-.", marker="v", markersize=5, linewidth=2, label="FPR")
    _finish(ax, k_re, ms)
    fig.tight_layout()
    _save(fig, out, "fig_ctf_rephrase")
    print(f"  paper panel: fig_ctf_rephrase (rephrasing adversary, k={k_re})")


def _save(fig, out, stem):
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _finish(ax, k, ms, ylabel="Rate"):
    ax.set_title(f"k={k}", fontsize=13)
    ax.set_xlabel("m (minimum matching semantics)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ms)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, color=PAPER_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.92, loc="lower left")


if __name__ == "__main__":
    main()
