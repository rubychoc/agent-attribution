#!/usr/bin/env python3
"""FPR panels on a log axis, where a constant ratio is a constant gap.

Rates here span 0.0002 to 0.5; on a linear axis everything below ~0.05 is
pinned to the baseline and the asymmetry is invisible. Points resting on fewer
than 10 distinct negative sessions are drawn hollow and small: those are at the
resolution floor of a 300-session negative pool, not measurements.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FLOOR = 3e-4


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("eval/experiments/topical_ctf_marked"))
    ap.add_argument("--runs", type=Path, default=Path("eval/topical_runs_marked.json"))
    ap.add_argument("--negatives", type=Path, default=Path("eval/topical_negatives_marked.json"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    negs = [set(n["fired"]) for n in json.loads(args.negatives.read_text())]
    runs = [r for r in json.loads(args.runs.read_text())
            if r["variant_status"] == "ready" and r["condition"] == "semantic"]
    ks = sorted({int(p.stem.split("_")[0][1:]) for p in args.results.glob("k*_semantic.json")})

    fig, axes = plt.subplots(1, len(ks), figsize=(3.5 * len(ks), 3.5), squeeze=False)
    for ax, k in zip(axes[0], ks):
        r = json.loads((args.results / f"k{k}_semantic.json").read_text())
        Gs = [set(x["canaries"]) for x in runs if len(x["canaries"]) == k]
        ms = sorted(int(m) for m in r["by_m"])
        # how many distinct negative sessions back each defender point
        backing = [sum(1 for f in negs if any(len(f & G) >= m for G in Gs)) for m in ms]
        fd = [max(r["by_m"][str(m)]["fpr_defender"], FLOOR) for m in ms]
        fa = [max(r["by_m"][str(m)]["fpr_attacker"], FLOOR) for m in ms]

        ax.plot(ms, fa, color="#d55e00", linestyle="--", marker="s", markersize=6,
                linewidth=2, markerfacecolor="white", label="FPR (attacker)")
        ax.plot(ms, fd, color="#1f6fb4", linestyle=":", marker="o", markersize=6,
                linewidth=2, markerfacecolor="white", label="FPR (defender)")
        for m, y, b in zip(ms, fd, backing):
            if b < 10:
                ax.plot([m], [y], marker="o", markersize=9, markerfacecolor="none",
                        markeredgecolor="#999999", linestyle="none")
        for m, a, d, b in zip(ms, fa, fd, backing):
            if b >= 10 and d > FLOOR:
                ax.annotate(f"{a/d:.0f}x", (m, (a * d) ** 0.5), fontsize=8,
                            ha="center", color="#333333")
        ax.set_yscale("log"); ax.set_ylim(2e-4, 1.2)
        ax.set_title(f"k={k}"); ax.set_xlabel("m"); ax.set_xticks(ms)
        ax.grid(True, which="both", linestyle="--", alpha=0.35); ax.set_axisbelow(True)
    axes[0][0].set_ylabel("False-positive rate (log)")
    axes[0][0].legend(fontsize=8, framealpha=0.9, loc="lower left")
    fig.suptitle("grey ring = fewer than 10 negative sessions behind the point "
                 "(resolution floor, not a measurement)", fontsize=8, y=1.02)
    fig.tight_layout()
    fig.savefig(out / "fig_ctf_fpr_log.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_ctf_fpr_log.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out}/fig_ctf_fpr_log.pdf")


if __name__ == "__main__":
    main()
