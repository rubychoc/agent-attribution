#!/usr/bin/env python3
"""Check the m-of-k rate arithmetic against hand-computed values.

CPU only, no model. Run it after touching the bitmask code:

    python test_rates.py
"""
import numpy as np

import labels as L
from compute_tpr_fpr import pack, pair_survival, rates

A, B, C, D = L.LABELS[0], L.LABELS[1], L.LABELS[2], L.LABELS[3]
E, F, G_ = L.LABELS[5], L.LABELS[6], L.LABELS[7]


def mask(*names) -> np.uint32:
    v = np.zeros((1, len(L.LABELS)), dtype=bool)
    for name in names:
        v[0, L.INDEX[name]] = True
    return pack(v)[0]


def test_rates():
    """The worked example from the README: G = {A, B, C}, k = 3."""
    g = np.array([mask(A, B, C)] * 3, dtype=np.uint32)
    pos = np.array([
        mask(A, B, D),  # 2 of G fire, 3 labels total
        mask(A),        # 1 of G,      1 total
        mask(B, C, A),  # 3 of G,      3 total
    ], dtype=np.uint32)
    neg = np.array([
        mask(D),        # 0 of G, 1 total
        mask(D, A),     # 1 of G, 2 total
        mask(E, F, G_), # 0 of G, 3 total
        0,              # nothing fires
    ], dtype=np.uint32)

    out = rates(pos, g, neg, k=3)
    third = round(1 / 3, 6)
    two_thirds = round(2 / 3, 6)

    assert [out[m]["tpr_defender"] for m in (1, 2, 3)] == [1.0, two_thirds, third]
    assert [out[m]["tpr_attacker"] for m in (1, 2, 3)] == [1.0, two_thirds, two_thirds]
    assert [out[m]["fpr_attacker"] for m in (1, 2, 3)] == [0.75, 0.5, 0.25]
    assert [out[m]["fpr_defender"] for m in (1, 2, 3)] == [0.25, 0.0, 0.0]

    # The whole point of the figure: the attacker never misses what the
    # defender catches, and pays for it in false positives.
    for m in (1, 2, 3):
        assert out[m]["tpr_attacker"] >= out[m]["tpr_defender"]
        assert out[m]["fpr_attacker"] >= out[m]["fpr_defender"]


def test_pair_survival_averages_over_canaries():
    """FPR_defender must average over distinct canary sets, not reuse one."""
    neg = np.array([mask(D), mask(D, A), mask(E, F, G_), 0], dtype=np.uint32)
    canaries = np.array([mask(A, B, C), mask(E, F, G_)], dtype=np.uint32)
    # 8 pairs. |fired ∩ G| is 0,1,0,0 against the first canary and
    # 0,0,3,0 against the second.
    assert pair_survival(neg, canaries, 3) == [0.25, 0.125, 0.125]


def test_block_size_does_not_change_the_answer():
    rng = np.random.default_rng(0)
    neg = rng.integers(0, 1 << 28, size=500, dtype=np.uint64).astype(np.uint32)
    canaries = rng.integers(0, 1 << 28, size=40, dtype=np.uint64).astype(np.uint32)
    assert pair_survival(neg, canaries, 6) == pair_survival(neg, canaries, 6, block=7)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  {name} OK")
    print("PASS")
