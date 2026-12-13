#!/usr/bin/env python3
"""Step 6 panels in the paper's style.

Full-knowledge panel per k: FPR (attacker) = adversary broad-rule drop rate on unmarked, FPR (defender) = vendor
false-match rate on unmarked; 98,778 unmarked test conversations; per-semantic threshold level from step5/thresholds.json.
Without --tpr: no TPR curve (FPR only), writes full_knowledge_k{k}_fpr{lev}pct.{pdf,png}.
With --tpr (step 7): adds "TPR" = share of marked test messages (results/step7_marked/marked_metrics.json) with
>= m of their own K's heads firing, writes full_knowledge_k{k}_fpr{lev}pct_tpr.{pdf,png}.
Reads results/step6/test_unmarked_metrics.json; writes results/step6/figs/paper_style/.
"""
import os
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
_DATA = os.environ.get("COMM_MSG_DATA", os.path.join(_ROOT, "workdir"))  # intermediate and shipped data

RES = Path(_ROOT + "/results/step6")
OUT = RES / "figs" / "paper_style"
BLUE, ORANGE = "steelblue", "tomato"


def panel(M, lev, k, out, MK=None):
    L = M["levels"][lev]; ms = list(range(1, k + 1))
    att = [L["adversary"][str(m)]["all"][0] for m in ms]
    dfn = [L["vendor"][str(k)][str(m)][0] for m in ms]
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"axes.edgecolor": "0.8", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.3, 1.95))
    if MK is not None:
        tpr = [MK["levels"][lev][str(k)]["tpr"][str(m)][0] for m in ms]
        ax.plot(ms, tpr, label="TPR", color=BLUE, linestyle="-", marker="o", linewidth=1.5, markersize=4)
    ax.plot(ms, att, label="FPR (attacker)", color=ORANGE, linestyle=":", marker="s", linewidth=1.5, markersize=4)
    ax.plot(ms, dfn, label="FPR (defender)", color=ORANGE, linestyle="-", marker="s", linewidth=1.5, markersize=4)
    ax.set_xticks(range(1, k + 1)); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("m (minimum matching semantics)", fontsize=10); ax.set_ylabel("Rate", fontsize=10)
    ax.tick_params(labelsize=9)
    for s in ax.spines.values(): s.set_visible(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=8, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{out}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    global OUT
    av = sys.argv[1:]
    mk_path = av[av.index("--marked") + 1] if "--marked" in av else RES.parent / "step7_marked" / "marked_metrics.json"
    if "--out" in av: OUT = Path(av[av.index("--out") + 1])
    OUT.mkdir(parents=True, exist_ok=True)
    M = json.load(open(RES / "test_unmarked_metrics.json"))
    MK = json.load(open(mk_path)) if "--tpr" in av else None
    for lev in M["levels"]:
        for k in (5, 7, 9):
            panel(M, lev, k, f"full_knowledge_k{k}_fpr{float(lev) * 100:g}pct" + ("_tpr" if MK else ""), MK)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
