#!/usr/bin/env python3
"""Generate the paper's combined 2x3 vendor detection figure (Figure 7).

Layout:
  Columns: (a) Web, (b) Communication, (c) Cyber
  Top row:    No attack, no-knowledge rephrasing, partial-knowledge mapping, and vendor FPR
              (Web k=5, Communication k=9 at 30% per-head cutoff, Cyber k=7)
  Bottom row: Full-knowledge session dropping (vendor TPR, vendor FPR, adversary discard rate)
              (Web k=7, Communication k=9 at 30% per-head cutoff, Cyber k=7)

All inputs are read directly from committed data inside this repository:
  - Web:   web_agents/semantic_canaries/results/submitted/{rephrase,full_knowledge}/
  - Comm:  paper_figures/data/comm_natural/ (or --comm-dir)
  - Cyber: cyber_agents/eval/experiments/topical_ctf_t02_holdout/

Usage:
  python3 paper_figures/make_combined_fig7.py
  python3 paper_figures/make_combined_fig7.py --out paper_figures/vendor_detection_combined.pdf --png
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

TPR_COLOR = "steelblue"
FPR_COLOR = "tomato"
LS_MAP = (0, (5, 2))
LW = 1.15
MS = 2.5


def resolve_comm_dir(comm_dir: Path | None) -> Path:
    if comm_dir is not None:
        return comm_dir
    for candidate in (
        REPO / "communication_agents" / "results",
        HERE / "data" / "comm_natural",
    ):
        if (candidate / "figure7_rephrase_mapping.csv").exists() and (candidate / "figure9_full_knowledge.csv").exists():
            return candidate
    raise SystemExit(
        "[error] Could not locate figure7_rephrase_mapping.csv and figure9_full_knowledge.csv. "
        "Pass --comm-dir."
    )


def load_web() -> tuple[dict, dict]:
    sub = REPO / "web_agents" / "semantic_canaries" / "results" / "submitted"
    w_clean = json.loads((sub / "rephrase" / "clean.json").read_text())["k5"]["by_m"]
    w_none = json.loads((sub / "rephrase" / "none.json").read_text())["k5"]["by_m"]
    w_part = json.loads((sub / "rephrase" / "partial.json").read_text())["k5"]["by_m"]
    ms5 = [1, 2, 3, 4, 5]
    web_top = {
        "m": ms5, "k": 5,
        "tpr": [w_clean[str(m)]["tpr"] for m in ms5],
        "tpr_reph": [w_none[str(m)]["tpr"] for m in ms5],
        "tpr_map": [w_part[str(m)]["tpr"] for m in ms5],
        "fpr": [w_clean[str(m)]["fpr"] for m in ms5],
    }

    w9_def = json.loads((sub / "full_knowledge" / "defender_doc_tpr_fpr_by_k.json").read_text())["k7"]["by_m"]
    w9_atk = json.loads((sub / "full_knowledge" / "attacker_doc_tpr_fpr_by_k.json").read_text())["k7"]["by_m"]
    ms7 = [1, 2, 3, 4, 5, 6, 7]
    web_bot = {
        "m": ms7, "k": 7,
        "tpr": [w9_def[str(m)]["tpr"] for m in ms7],
        "fpr": [w9_def[str(m)]["fpr"] for m in ms7],
        "fpr_drop": [w9_atk[str(m)]["fpr"] for m in ms7],
    }
    return web_top, web_bot


def load_comm(comm_dir: Path) -> tuple[dict, dict]:
    with (comm_dir / "figure7_rephrase_mapping.csv").open(newline="") as fh:
        c7_rows = sorted(
            [r for r in csv.DictReader(fh)
             if abs(float(r["threshold_level"]) - 0.3) < 1e-9 and int(r["k"]) == 9],
            key=lambda r: int(r["m"]),
        )
    comm_top = {
        "m": [int(r["m"]) for r in c7_rows], "k": 9,
        "tpr": [float(r["tpr_no_attack"]) for r in c7_rows],
        "tpr_reph": [float(r["tpr_no_knowledge_rephrase"]) for r in c7_rows],
        "tpr_map": [float(r["tpr_partial_knowledge_mapping"]) for r in c7_rows],
        "fpr": [float(r["fpr_no_attack_vendor"]) for r in c7_rows],
    }

    with (comm_dir / "figure9_full_knowledge.csv").open(newline="") as fh:
        c9_rows = sorted(
            [r for r in csv.DictReader(fh)
             if abs(float(r["threshold_level"]) - 0.3) < 1e-9 and int(r["k"]) == 9],
            key=lambda r: int(r["m"]),
        )
    comm_bot = {
        "m": [int(r["m"]) for r in c9_rows], "k": 9,
        "tpr": [float(r["tpr"]) for r in c9_rows],
        "fpr": [float(r["fpr_defender_vendor"]) for r in c9_rows],
        "fpr_drop": [float(r["fpr_attacker_discard"]) for r in c9_rows],
    }
    return comm_top, comm_bot


def load_cyber() -> tuple[dict, dict]:
    cdir = REPO / "cyber_agents" / "eval" / "experiments" / "topical_ctf_t02_holdout"
    cy_clean = json.loads((cdir / "k7_semantic.json").read_text())["by_m"]
    cy_none = json.loads((cdir / "k7_semantic-no_knowledge.json").read_text())["by_m"]
    cy_part = json.loads((cdir / "k7_semantic-partial_knowledge.json").read_text())["by_m"]
    ms7 = [1, 2, 3, 4, 5, 6, 7]
    cyber_top = {
        "m": ms7, "k": 7,
        "tpr": [cy_clean[str(m)]["tpr_defender"] for m in ms7],
        "tpr_reph": [cy_none[str(m)]["tpr_defender"] for m in ms7],
        "tpr_map": [cy_part[str(m)]["tpr_defender"] for m in ms7],
        "fpr": [cy_clean[str(m)]["fpr_defender"] for m in ms7],
    }

    with (cdir / "paper_figures" / "fig9_cyber_count_test_k7.csv").open(newline="") as fh:
        cy9_rows = sorted(list(csv.DictReader(fh)), key=lambda r: int(r["m"]))
    cyber_bot = {
        "m": [int(r["m"]) for r in cy9_rows], "k": 7,
        "tpr": [float(r["tpr"]) for r in cy9_rows],
        "fpr": [float(r["fpr_defender"]) for r in cy9_rows],
        "fpr_drop": [float(r["fpr_attacker"]) for r in cy9_rows],
    }
    return cyber_top, cyber_bot


def render(top_data: list[dict], bot_data: list[dict], out_pdf: Path, write_png: bool = False) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "axes.edgecolor": "0.75",
        "axes.linewidth": 0.65,
        "grid.color": "#dcdcdc",
        "grid.linewidth": 0.55,
    })

    fig, axes = plt.subplots(2, 3, figsize=(3.45, 3.35), sharey=True)
    col_labels = ["(a) Web", "(b) Comm.", "(c) Cyber"]

    for col, d in enumerate(top_data):
        ax = axes[0, col]
        m = d["m"]
        ax.plot(m, d["tpr"], color=TPR_COLOR, ls="-", marker="o", lw=LW, ms=MS, zorder=4)
        ax.plot(m, d["tpr_reph"], color=TPR_COLOR, ls=":", marker="o", lw=LW, ms=MS, zorder=3)
        ax.plot(m, d["tpr_map"], color=TPR_COLOR, ls=LS_MAP, marker="^", lw=LW, ms=MS, zorder=3)
        ax.plot(m, d["fpr"], color=FPR_COLOR, ls="-", marker="s", lw=LW, ms=MS, zorder=4)
        ax.set_title(f"$k={d['k']}$", fontsize=6.8, pad=2.5, color="#333333")
        ticks = [1, 3, 5, 7, 9] if d["k"] == 9 else ([1, 3, 5, 7] if d["k"] == 7 else m)
        ax.set_xticks(ticks)
        ax.set_xlim(min(m) - 0.35, max(m) + 0.35)
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(labelsize=6.0, pad=1.8)

    for col, d in enumerate(bot_data):
        ax = axes[1, col]
        m = d["m"]
        ax.plot(m, d["tpr"], color=TPR_COLOR, ls="-", marker="o", lw=LW, ms=MS, zorder=4)
        ax.plot(m, d["fpr_drop"], color=FPR_COLOR, ls=":", marker="s", lw=LW, ms=MS, zorder=3)
        ax.plot(m, d["fpr"], color=FPR_COLOR, ls="-", marker="s", lw=LW, ms=MS, zorder=4)
        ax.set_title(f"$k={d['k']}$", fontsize=6.8, pad=2.5, color="#333333")
        ticks = [1, 3, 5, 7, 9] if d["k"] == 9 else ([1, 3, 5, 7] if d["k"] == 7 else m)
        ax.set_xticks(ticks)
        ax.set_xlim(min(m) - 0.35, max(m) + 0.35)
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(labelsize=6.0, pad=1.8)
        if col == 1:
            ax.set_xlabel("$m$ (min. matching semantics)", fontsize=6.6, labelpad=2.5)

    for row in range(2):
        axes[row, 0].set_ylabel("Rate", fontsize=6.6, labelpad=3)

    fig.subplots_adjust(left=0.115, right=0.985, top=0.885, bottom=0.255, wspace=0.12, hspace=0.72)
    cx = 0.55
    fig.text(cx, 0.968, "Adversary: Naive, Rephrasing, Mapping", ha="center", va="top",
             fontsize=7.6, fontweight="bold", color="#111111")
    fig.text(cx, 0.578, "Adversary: Dropping", ha="center", va="top",
             fontsize=7.6, fontweight="bold", color="#111111")
    for col, clabel in enumerate(col_labels):
        axes[1, col].text(
            0.5, -0.46, clabel, transform=axes[1, col].transAxes,
            ha="center", va="top", fontsize=7.0, color="#111111",
        )

    handles = [
        Line2D([0], [0], color=TPR_COLOR, ls="-", marker="o", lw=LW, ms=MS, label="TPR (naive)"),
        Line2D([0], [0], color=TPR_COLOR, ls=":", marker="o", lw=LW, ms=MS, label="TPR (rephrasing)"),
        Line2D([0], [0], color=TPR_COLOR, ls=LS_MAP, marker="^", lw=LW, ms=MS, label="TPR (mapping)"),
        Line2D([0], [0], color=FPR_COLOR, ls="-", marker="s", lw=LW, ms=MS, label="FPR (vendor)"),
        Line2D([0], [0], color=FPR_COLOR, ls=":", marker="s", lw=LW, ms=MS, label="FPR (dropping)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(cx, 0.005),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#d0d0d0",
        framealpha=0.95,
        fontsize=6.2,
        handlelength=1.65,
        handletextpad=0.45,
        columnspacing=0.85,
        borderpad=0.38,
        labelspacing=0.35,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Wrote {out_pdf}")
    if write_png:
        out_png = out_pdf.with_suffix(".png")
        fig.savefig(out_png, dpi=240, bbox_inches="tight")
        print(f"Wrote {out_png}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate combined 2x3 Figure 7 (Web, Communication, Cyber).")
    ap.add_argument("--comm-dir", type=Path, default=None, help="Directory with natural-conversation CSVs")
    ap.add_argument("--out", type=Path, default=HERE / "vendor_detection_combined.pdf", help="Output PDF path")
    ap.add_argument("--png", action="store_true", help="Also write a 240-DPI PNG next to the PDF")
    args = ap.parse_args()

    comm_dir = resolve_comm_dir(args.comm_dir)
    web_top, web_bot = load_web()
    comm_top, comm_bot = load_comm(comm_dir)
    cyber_top, cyber_bot = load_cyber()
    render([web_top, comm_top, cyber_top], [web_bot, comm_bot, cyber_bot], args.out, write_png=args.png)


if __name__ == "__main__":
    main()
