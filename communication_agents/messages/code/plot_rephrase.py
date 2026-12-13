#!/usr/bin/env python3
"""Fig 7 panel (b): k=5, TPR no attack / rephrase (no knowledge) / mapping (partial knowledge, attacker
detects at 0.5%) and vendor FPR on unmarked, vs m, in the paper's line styles.
Data: results/step8_attacks/attack_metrics.json (eval_k5). Level = per-semantic threshold (default 0.1 = 10%)."""
import os
import json, sys, matplotlib
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # communication_agents/messages
_DATA = os.environ.get("COMM_MSG_DATA", os.path.join(_ROOT, "workdir"))  # intermediate and shipped data
matplotlib.use("Agg"); import matplotlib.pyplot as plt
LEV = sys.argv[1] if len(sys.argv) > 1 else "0.1"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
d = json.load(open(_ROOT + "/results/step8_attacks/attack_metrics.json"))["sets"][f"eval_k{K}"]["stages"]
ms = list(range(1, K + 1))
g = lambda st, f: [d[st]["levels"][LEV]["by_m"][str(m)][f][0] for m in ms]
series = [("TPR (no attack)", g("none", "tpr"), "-", "o", "steelblue"),
          ("TPR (no knowledge)", g("rephrase", "tpr"), ":", "o", "steelblue"),
          ("TPR (partial knowledge)", g("map_det005", "tpr"), "--", "^", "steelblue"),
          ("FPR (no attack)", g("none", "vendor_fpr"), "-", "s", "tomato")]
plt.style.use("seaborn-v0_8-whitegrid"); plt.rcParams.update({"axes.edgecolor": "0.8", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(4.45 if K == 5 else 5.2, 1.72))
for lab, ys, ls, mk, c in series:
    ax.plot(ms, ys, label=lab, color=c, linestyle=ls, marker=mk, linewidth=1.7, markersize=4.5)
    print(f"{lab:26s}", " ".join(f"m{m}={y:.4f}" for m, y in zip(ms, ys)))
ax.set_xticks(ms); ax.set_ylim(-0.02, 1.02); ax.set_yticks([0, .2, .4, .6, .8, 1.0])
ax.set_xlabel("m (minimum matching semantics)", fontsize=10); ax.set_ylabel("Rate", fontsize=10); ax.tick_params(labelsize=9)
for s in ax.spines.values(): s.set_visible(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.31), ncol=2, fontsize=8, frameon=False)
out = f"{_ROOT}/results/step6/figs/paper_style/communications_rephrase_k{K}_fpr{float(LEV)*100:g}pct"
for e in ("pdf", "png"): fig.savefig(f"{out}.{e}", bbox_inches="tight", dpi=200)
print("wrote", out)
