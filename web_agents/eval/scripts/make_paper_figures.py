#!/usr/bin/env python3
"""Redraw the two web panels, in the paper's shared style.

    full-knowledge   TPR, FPR (attacker), FPR (defender) vs m, at one k
    rephrase         defender TPR under the three adversaries, and their
                     shared FPR, at one k

Two sources, because the submitted panels and the committed per-condition
results are at different operating points and neither can stand in for the
other:

  --source submitted   (default)  -> ../figures/
      semantic_canaries/results/submitted/. Per-class FPR target 0.10
      (full-knowledge) and 0.30 (rephrase), over a canary library with
      web_app_tool, legacy_cms_boilerplate and navigation_heavy removed.
      These are the panels in the paper, and this reproduces them.

  --source verified               -> ../figures/regenerated/
      semantic_canaries/results/verified/. Per-class FPR target 0.01 over all
      28 labels, written by compute_tpr_fpr.py. The same quantities under a
      stricter threshold and the full library, so the curves are lower; it is a
      different measurement, not a redraw.

Both read committed JSON and recompute every point, so no figure here can drift
from the numbers it claims to show. The PDF CreationDate is pinned below, so a
redraw is byte-identical on the same matplotlib and re-running leaves a clean
checkout clean.

WHY THE THREE SEMANTICS ARE DROPPED. Per-semantic AUCs of 0.549, 0.529 and
0.464 mean the detector cannot separate them; they are near-universal
boilerplate whose predictions are close to always-on. Requiring every one of a
document's semantics to fire let one of them sink an otherwise-detected page.
`results/submitted/*/drop_semantics_provenance.json` records exactly which
documents and labels that removal touched.

ATTACKER TPR. The submitted full-knowledge panel draws ONE TPR curve: in that
pipeline the attacker differs from the defender in FPR only, so the two TPRs
are identical and the script asserts it. `compute_tpr_fpr.py` defines the
attacker as GT-blind on both axes, so under --source verified its
`tpr_attacker` is strictly the larger and the defender's is plotted.
"""
import argparse
import json
import os
import sys
from pathlib import Path

# Pin the PDF CreationDate so re-running is a no-op on the working tree rather
# than a timestamp-only diff on tracked figures. Matplotlib honours this; the
# value is arbitrary and fixed. Set it before paper_style imports matplotlib.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")  # 2025-01-01T00:00:00Z

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import paper_style as ps  # noqa: E402

_RESULTS = _HERE.parent.parent / "semantic_canaries" / "results"
_FIGURES = _HERE.parent / "figures"


# --------------------------------------------------------------- submitted --
def _entry(path: Path, k: int) -> dict:
    """One k's entry from a doc_tpr_fpr_by_k.json, keyed k1..kN."""
    doc = json.loads(path.read_text())
    for value in doc.values():
        if isinstance(value, dict) and value.get("k") == k:
            return value
    raise SystemExit(f"[fatal] no k={k} entry in {path}")


def _by_m(entry: dict, field: str) -> tuple[list[int], list[float]]:
    ms = sorted(entry["by_m"], key=int)
    return [int(m) for m in ms], [entry["by_m"][m][field] for m in ms]


def submitted(results: Path, out_dir: Path, k_full: int, k_reph: int) -> None:
    fk = results / "submitted" / "full_knowledge"
    d_ent, a_ent = (_entry(fk / f"{s}_doc_tpr_fpr_by_k.json", k_full)
                    for s in ("defender", "attacker"))
    ms, tpr_d = _by_m(d_ent, "tpr")
    _, fpr_d = _by_m(d_ent, "fpr")
    _, tpr_a = _by_m(a_ent, "tpr")
    _, fpr_a = _by_m(a_ent, "fpr")
    assert tpr_d == tpr_a, "attacker/defender TPR diverged; cannot draw one curve"

    fig, ax = ps.new_axes()
    ps.draw(ax, ms, tpr_d, fpr_a, fpr_d)
    ps.finish(ax, ms)
    ps.save(fig, out_dir / "web_full_knowledge.pdf")
    print(f"\nfull-knowledge  k={k_full}  n_queries={d_ent['n_queries']}  "
          f"n_corpus={d_ent['n_corpus']}")
    print(f"{'m':>2}{'TPR':>9}{'FPR att':>10}{'FPR def':>10}")
    for i, m in enumerate(ms):
        print(f"{m:>2}{tpr_d[i]:>9.3f}{fpr_a[i]:>10.4f}{fpr_d[i]:>10.4f}")

    rp = results / "submitted" / "rephrase"
    conds = [("clean", "tpr_no_attack"), ("none", "tpr_no_know"),
             ("partial", "tpr_partial")]
    tpr, fpr, ms = {}, {}, None
    for cond, _ in conds:
        e = json.loads((rp / f"{cond}.json").read_text())[f"k{k_reph}"]
        ms, tpr[cond] = _by_m(e, "tpr")
        _, fpr[cond] = _by_m(e, "fpr")

    fig, ax = ps.new_axes()
    ps.draw_series(ax, ms, [(style, tpr[c]) for c, style in conds])
    # One FPR line: the adversaries rewrite only the positives, so all three
    # score the same negatives. Drawing three would invent a distinction; the
    # measured spread is printed so the claim stays checkable.
    spread = max(abs(fpr[c][i] - fpr["clean"][i])
                 for c, _ in conds for i in range(len(ms)))
    ps.draw_series(ax, ms, [("fpr_no_attack", fpr["clean"])])
    ps.finish(ax, ms, ncol=2)
    ps.save(fig, out_dir / "web_rephrase.pdf")
    print(f"\nrephrase  k={k_reph}  n_queries="
          f"{json.loads((rp / 'clean.json').read_text())[f'k{k_reph}']['n_queries']}")
    print(f"{'m':>2}" + "".join(f"{'TPR ' + c:>14}" for c, _ in conds)
          + f"{'FPR (shared)':>14}")
    for i, m in enumerate(ms):
        print(f"{m:>2}" + "".join(f"{tpr[c][i]:>14.3f}" for c, _ in conds)
              + f"{fpr['clean'][i]:>14.5f}")
    print(f"\nmax FPR spread across the three runs: {spread:.2e}")


# ---------------------------------------------------------------- verified --
def _verified(results: Path, cond: str, k: int) -> dict:
    path = results / "verified" / cond / f"k{k}.json"
    if not path.exists():
        raise SystemExit(f"[fatal] no such result file: {path}")
    return json.loads(path.read_text())


def verified(results: Path, out_dir: Path, k_full: int, k_reph: int) -> None:
    d = _verified(results, "clean", k_full)
    ms = sorted(d["by_m"], key=int)
    grab = lambda src, f: [src["by_m"][m][f] for m in ms]  # noqa: E731
    ms_i = [int(m) for m in ms]

    fig, ax = ps.new_axes()
    ps.draw(ax, ms_i, grab(d, "tpr_defender"),
            grab(d, "fpr_attacker"), grab(d, "fpr_defender"))
    ps.finish(ax, ms_i)
    ps.save(fig, out_dir / "web_full_knowledge.pdf")
    print(f"\nfull-knowledge  k={k_full}  n_pos={d['n_pos']}  "
          f"n_neg={d['n_neg_used']}  fpr_target={d['fpr_target']}")
    print(f"{'m':>2}{'TPR def':>10}{'TPR att':>10}{'FPR att':>10}{'FPR def':>10}")
    for i, m in enumerate(ms_i):
        print(f"{m:>2}{grab(d,'tpr_defender')[i]:>10.3f}"
              f"{grab(d,'tpr_attacker')[i]:>10.3f}"
              f"{grab(d,'fpr_attacker')[i]:>10.4f}"
              f"{grab(d,'fpr_defender')[i]:>10.4f}")

    conds = [("clean", "tpr_no_attack"), ("none", "tpr_no_know"),
             ("partial", "tpr_partial")]
    docs = {c: _verified(results, c, k_reph) for c, _ in conds}
    ms = sorted(docs["clean"]["by_m"], key=int)
    ms_i = [int(m) for m in ms]
    tpr = {c: [docs[c]["by_m"][m]["tpr_defender"] for m in ms] for c, _ in conds}
    fpr = {c: [docs[c]["by_m"][m]["fpr_defender"] for m in ms] for c, _ in conds}

    fig, ax = ps.new_axes()
    ps.draw_series(ax, ms_i, [(style, tpr[c]) for c, style in conds])
    spread = max(abs(fpr[c][i] - fpr["clean"][i])
                 for c, _ in conds for i in range(len(ms_i)))
    ps.draw_series(ax, ms_i, [("fpr_no_attack", fpr["clean"])])
    ps.finish(ax, ms_i, ncol=2)
    ps.save(fig, out_dir / "web_rephrase.pdf")
    print(f"\nrephrase  k={k_reph}  fpr_target={docs['clean']['fpr_target']}")
    print(f"{'m':>2}" + "".join(f"{'TPR ' + c:>14}" for c, _ in conds)
          + f"{'FPR (shared)':>14}")
    for i, m in enumerate(ms_i):
        print(f"{m:>2}" + "".join(f"{tpr[c][i]:>14.3f}" for c, _ in conds)
              + f"{fpr['clean'][i]:>14.5f}")
    print(f"\nmax FPR spread across the three runs: {spread:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["submitted", "verified"],
                    default="submitted")
    ap.add_argument("--results", type=Path, default=_RESULTS)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: ../figures for submitted, "
                         "../figures/regenerated for verified")
    ap.add_argument("--k-full", type=int, default=7)
    ap.add_argument("--k-rephrase", type=int, default=5)
    args = ap.parse_args()

    out = args.out_dir or (_FIGURES if args.source == "submitted"
                           else _FIGURES / "regenerated")
    out.mkdir(parents=True, exist_ok=True)
    (submitted if args.source == "submitted" else verified)(
        args.results, out, args.k_full, args.k_rephrase)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
