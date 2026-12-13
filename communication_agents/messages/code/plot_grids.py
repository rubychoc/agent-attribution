#!/usr/bin/env python3
"""Two overview grids, paper line styles, with a big title:
  FIGURE 7 (rephrasing / mapping): TPR no attack, no knowledge, partial knowledge + vendor FPR, from attack_metrics.json
  FIGURE 9 (full knowledge, session dropping): TPR, FPR (attacker), FPR (defender), from marked_metrics.json + test_unmarked_metrics.json
Rows = per-semantic threshold level (30, 10, 5, 1%), columns = k (5, 7, 9), x = m."""
import os
import json, matplotlib
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
_DATA = os.environ.get("COMM_MSG_DATA", os.path.join(_ROOT, "workdir"))  # intermediate and shipped data
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = _ROOT + "/results"
OUT = f"{H}/step6/figs/paper_style"
A = json.load(open(f"{H}/step8_attacks/attack_metrics.json"))["sets"]
MK = json.load(open(f"{H}/step7_marked/marked_metrics.json"))["levels"]
UM = json.load(open(f"{H}/step6/test_unmarked_metrics.json"))["levels"]
LEVS, KS = ("0.3", "0.1", "0.05", "0.01"), (5, 7, 9)
B, O = "steelblue", "tomato"
plt.style.use("seaborn-v0_8-whitegrid"); plt.rcParams.update({"axes.edgecolor": "0.8", "pdf.fonttype": 42})


def grid(title, sub, panel, fname):
    fig, axs = plt.subplots(4, 3, figsize=(13, 11.5), sharey=True)
    for r, L in enumerate(LEVS):
        for c, K in enumerate(KS):
            ax = axs[r, c]; ms = list(range(1, K + 1))
            for lab, ys, ls, mk, col in panel(L, K, ms):
                ax.plot(ms, ys, label=lab, color=col, linestyle=ls, marker=mk, linewidth=1.7, markersize=4.2)
            ax.set_xticks(ms); ax.set_ylim(-0.02, 1.02)
            if r == 0: ax.set_title(f"k = {K}", fontsize=13)
            if c == 0: ax.set_ylabel(f"{float(L) * 100:g}% per-semantic\nthreshold\n\nRate", fontsize=11)
            if r == 3: ax.set_xlabel("m (minimum matching semantics)", fontsize=11)
            for s in ax.spines.values(): s.set_visible(True)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(title, fontsize=40, fontweight="bold", y=0.995)
    fig.text(0.5, 0.932, sub, ha="center", fontsize=13, color="0.25")
    fig.tight_layout(rect=(0, 0.035, 1, 0.928))
    for e in ("png", "pdf"): fig.savefig(f"{OUT}/{fname}.{e}", dpi=150, bbox_inches="tight")
    print("wrote", f"{OUT}/{fname}.png")


def fig7(L, K, ms):
    d = A[f"eval_k{K}"]["stages"]; g = lambda st, f: [d[st]["levels"][L]["by_m"][str(m)][f][0] for m in ms]
    return [("TPR (no attack)", g("none", "tpr"), "-", "o", B), ("TPR (no knowledge)", g("rephrase", "tpr"), ":", "o", B),
            ("TPR (partial knowledge)", g("map_det005", "tpr"), "--", "^", B), ("FPR (no attack)", g("none", "vendor_fpr"), "-", "s", O)]


def fig9(L, K, ms):
    tpr = [MK[L][str(K)]["tpr"][str(m)][0] for m in ms]
    ven = [UM[L]["vendor"][str(K)][str(m)][0] for m in ms]
    adv = [UM[L]["adversary"][str(m)]["all"][0] for m in ms]
    return [("TPR", tpr, "-", "o", B), ("FPR (attacker)", adv, ":", "s", O), ("FPR (defender)", ven, "-", "s", O)]


grid("FIGURE 7", "Rephrasing (no knowledge) and mapping (partial knowledge) - communication messages", fig7, "FIGURE7_grid")
grid("FIGURE 9", "Full knowledge: session dropping - communication messages", fig9, "FIGURE9_grid")
