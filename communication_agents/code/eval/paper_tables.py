#!/usr/bin/env python3
"""Every communication number quoted in the paper's tables and text, read from results/.

  Table semantic-k5       Comm. row: k=5, m=3 -- TPR none / rephrased / mapped, vendor FPR
  Table full-knowledge    Comm. row: k=9, m=6 -- vendor TPR, vendor FPR, adversary discards
  Appendix comm-worst-case  vendor FPR on unmarked conversations vs. conversations
                            marked with a different key (k=5 m=2,3; k=9 m=5,6)
  Text                    k=9 m=4 TPR/FPR; rephrased k=5 m=2 TPR and FPR

FPR = clean_fpr_defender: the share of the 180,000 unmarked conversations that match.
Adversary discards = clean_fpr_attacker: the share of unmarked conversations with at
least m of the 30 markers detected (the full-knowledge count rule).
Wrong-key rate = seeded_fpr_defender: marked conversations searched with keys they do
not carry (appendix only).
All at the paper's operating point, per-marker FPR 0.5% (threshold 0.005).

    python code/eval/paper_tables.py
"""
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"
THRESHOLD = 0.005


def load(fn):
    out = {}
    for r in csv.DictReader(open(RES / fn)):
        if abs(float(r["threshold"]) - THRESHOLD) < 1e-12:
            out[(int(r["k"]), int(r["m"]))] = r
    return out


def pct(x, d=4):
    return f"{100 * float(x):.{d}f}%"


def main():
    b, r, mp = load("EVAL_180K.csv"), load("EVAL_REPHRASE.csv"), load("EVAL_MAPPING.csv")

    print("Table semantic-k5, Comm. row (k=5, m=3)")
    k, m = 5, 3
    print(f"  TPR none {float(b[k, m]['seeded_tpr_defender']):.3f} | reph. {float(r[k, m]['seeded_tpr_defender']):.3f}"
          f" | map {float(mp[k, m]['evasion_tpr_K']):.3f} | FPR {float(b[k, m]['clean_fpr_defender']):.2g}")

    print("\nTable full-knowledge, Comm. row (k=9, m=6)")
    k, m = 9, 6
    print(f"  vendor TPR {pct(b[k, m]['seeded_tpr_defender'], 1)} | vendor FPR {pct(b[k, m]['clean_fpr_defender'])}"
          f" | adversary discards {pct(b[k, m]['clean_fpr_attacker'])} | unmarked n {int(b[k, m]['n_clean']):,}")

    print("\nAppendix comm-worst-case")
    print("  k  m  unmarked     marked with another key")
    for k, m in [(5, 2), (5, 3), (9, 5), (9, 6)]:
        print(f"  {k}  {m}  {pct(b[k, m]['clean_fpr_defender']):>9}    {pct(b[k, m]['seeded_fpr_defender'], 2):>7}")

    print("\nText")
    k, m = 9, 4
    print(f"  k=9 m=4: TPR {pct(b[k, m]['seeded_tpr_defender'], 1)}, FPR {float(b[k, m]['clean_fpr_defender']):.2e}")
    k, m = 5, 2
    print(f"  rephrased k=5 m=2: TPR {float(r[k, m]['seeded_tpr_defender']):.3f}, FPR {float(b[k, m]['clean_fpr_defender']):.2e}")


if __name__ == "__main__":
    main()
