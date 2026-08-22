#!/usr/bin/env python3
"""Per-label thresholds calibrated on unmarked CTF sessions.

The shipped thresholds were calibrated on ~195k rich web documents. A CTF page
is far sparser, so that operating point does not transfer: at fpr=0.01 an
unmarked CTF session fires 0.65 labels, and the detector is effectively far
stricter here than the target implies.

Splits the negatives in half: one half sets the thresholds, the other is left
for evaluation. Calibrating and measuring on the same sessions would make the
defender's FPR equal the target by construction.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "web_agents" / "topical_canaries"))
import labels as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--negatives", type=Path, required=True)
    ap.add_argument("--target", type=float, default=0.01,
                    help="per-label false-positive rate on unmarked sessions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout-ids", type=Path, required=True)
    args = ap.parse_args()

    negs = json.loads(args.negatives.read_text())
    rng = random.Random(args.seed)
    order = list(range(len(negs)))
    rng.shuffle(order)
    half = len(order) // 2
    calib = [negs[i] for i in order[:half]]
    holdout = [negs[i] for i in order[half:]]

    thresholds = {}
    for label in L.LABELS:
        scores = np.array([n["scores"][label] for n in calib])
        # Highest score we are willing to let through: the (1-target) quantile.
        thresholds[label] = float(np.quantile(scores, 1.0 - args.target))

    args.out.write_text(json.dumps(thresholds, indent=1))
    args.holdout_ids.write_text(json.dumps([n["run"] for n in holdout]))

    fired_c = np.mean([sum(n["scores"][l] >= thresholds[l] for l in L.LABELS) for n in calib])
    fired_h = np.mean([sum(n["scores"][l] >= thresholds[l] for l in L.LABELS) for n in holdout])
    old = dict(zip(L.LABELS, L.thresholds(0.01)))
    fired_o = np.mean([sum(n["scores"][l] >= old[l] for l in L.LABELS) for n in holdout])
    print(f"calibrated on {len(calib)} sessions, {len(holdout)} held out")
    print(f"  labels firing per session, held out:")
    print(f"    web-calibrated thresholds (fpr 0.01): {fired_o:.2f}")
    print(f"    CTF-calibrated  (target {args.target}): {fired_h:.2f}   (calib split {fired_c:.2f})")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
