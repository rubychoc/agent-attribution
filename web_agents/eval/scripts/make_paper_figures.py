#!/usr/bin/env python3
"""Redraw the two web panels from the committed results, in the paper's style.

    full-knowledge   TPR, FPR (attacker), FPR (defender) vs m, at one k
    rephrase         defender TPR under the three adversaries, plus their
                     shared FPR, at one k

Both read `semantic_canaries/results/<bin>/<condition>/k<k>.json` — the files
`compute_tpr_fpr.py` writes — so a figure can never drift from the numbers it
claims to show.

WHAT THIS DOES NOT REPRODUCE
----------------------------
`../figures/web_full_knowledge.pdf` and `../figures/web_rephrase.pdf` are the
panels as submitted, and this script does NOT regenerate them byte-for-byte.
They were drawn at operating points that are not in the committed results:

    web_full_knowledge.pdf   per-class FPR target 0.10, canary library with
                             web_app_tool / legacy_cms_boilerplate /
                             navigation_heavy dropped
    web_rephrase.pdf         per-class FPR target 0.30, same reduced library
    committed results/       per-class FPR target 0.01, full 28-label library

So this writes to its own directory and leaves the submitted panels alone. The
curves it draws are the same quantities at a stricter FPR target over the whole
library; they are not the same numbers. Re-deriving the submitted operating
points needs the raw scores, which are not committed (see
`semantic_canaries/pipeline/README.md`).

ATTACKER TPR. The submitted full-knowledge panel drew a single TPR curve,
having asserted the two sides' TPRs were identical: in that pipeline the
attacker differed from the defender in FPR only. `compute_tpr_fpr.py` defines
the attacker as GT-blind on both axes, so its `tpr_attacker` (flag on any m
labels) is strictly the larger. This script plots the DEFENDER's TPR and prints
both, rather than averaging two things that are no longer the same measurement.
"""
import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import paper_style as ps  # noqa: E402

_RESULTS = _HERE.parent.parent / "semantic_canaries" / "results"
_DEFAULT_OUT = _HERE.parent / "figures" / "regenerated"


def load(results: Path, bin_by: str, condition: str, k: int) -> dict:
    path = results / bin_by / condition / f"k{k}.json"
    if not path.exists():
        raise SystemExit(f"[fatal] no such result file: {path}")
    return json.loads(path.read_text())


def series(doc: dict, field: str) -> tuple[list[int], list[float]]:
    ms = sorted(doc["by_m"], key=int)
    return [int(m) for m in ms], [doc["by_m"][m][field] for m in ms]


def full_knowledge(results: Path, bin_by: str, k: int, out_dir: Path) -> None:
    d = load(results, bin_by, "clean", k)
    ms, tpr_def = series(d, "tpr_defender")
    _, fpr_att = series(d, "fpr_attacker")
    _, fpr_def = series(d, "fpr_defender")
    _, tpr_att = series(d, "tpr_attacker")

    fig, ax = ps.new_axes()
    ps.draw(ax, ms, tpr_def, fpr_att, fpr_def)
    ps.finish(ax, ms)
    ps.save(fig, out_dir / "web_full_knowledge.pdf")

    print(f"\nfull-knowledge  k={k}  n_pos={d['n_pos']}  "
          f"n_neg={d['n_neg_used']}  fpr_target={d['fpr_target']}")
    print(f"{'m':>2}{'TPR def':>10}{'TPR att':>10}{'FPR att':>10}{'FPR def':>10}")
    for i, m in enumerate(ms):
        print(f"{m:>2}{tpr_def[i]:>10.3f}{tpr_att[i]:>10.3f}"
              f"{fpr_att[i]:>10.4f}{fpr_def[i]:>10.4f}")


def rephrase(results: Path, bin_by: str, k: int, out_dir: Path) -> None:
    # keyed by the style name in paper_style.REPHRASE_CURVES
    conds = [("clean", "tpr_no_attack"),
             ("none", "tpr_no_know"),
             ("partial", "tpr_partial")]
    tpr, fpr, ms = {}, {}, None
    for cond, _ in conds:
        d = load(results, bin_by, cond, k)
        ms, tpr[cond] = series(d, "tpr_defender")
        _, fpr[cond] = series(d, "fpr_defender")

    fig, ax = ps.new_axes()
    ps.draw_series(ax, ms, [(style, tpr[cond]) for cond, style in conds])

    # One FPR line. The adversaries rewrite only the positives, so all three
    # runs score the same negative pool; drawing three would invent a
    # distinction. The measured spread is printed below so the claim stays
    # checkable rather than asserted.
    spread = max(abs(fpr[c][i] - fpr["clean"][i])
                 for c, _ in conds for i in range(len(ms)))
    ps.draw_series(ax, ms, [("fpr_no_attack", fpr["clean"])])
    ps.finish(ax, ms, ncol=2)
    ps.save(fig, out_dir / "web_rephrase.pdf")

    print(f"\nrephrase  k={k}  fpr_target={load(results, bin_by, 'clean', k)['fpr_target']}")
    print(f"{'m':>2}" + "".join(f"{'TPR ' + c:>14}" for c, _ in conds)
          + f"{'FPR (shared)':>14}")
    for i, m in enumerate(ms):
        print(f"{m:>2}" + "".join(f"{tpr[c][i]:>14.3f}" for c, _ in conds)
              + f"{fpr['clean'][i]:>14.5f}")
    print(f"\nmax FPR spread across the three runs: {spread:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=_RESULTS)
    ap.add_argument("--bin-by", default="verified", choices=["verified", "file"])
    ap.add_argument("--k-full", type=int, default=7,
                    help="k for the full-knowledge panel (submitted: 7).")
    ap.add_argument("--k-rephrase", type=int, default=5,
                    help="k for the rephrase panel (submitted: 5).")
    ap.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_knowledge(args.results, args.bin_by, args.k_full, args.out_dir)
    rephrase(args.results, args.bin_by, args.k_rephrase, args.out_dir)
    print(f"\n-> {args.out_dir}")
    print("note: the submitted panels in ../figures/ use a different FPR target "
          "and a reduced canary library; see this script's docstring.")


if __name__ == "__main__":
    main()
