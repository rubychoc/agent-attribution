# Cyber panels for the shared figures

Everything needed to regenerate the two cyber panels without touching the
analysis pipeline. All three domains are being restyled to one size and
format, so this is deliberately standalone: two CSVs, one script, no repo
imports.

```bash
python make_panels.py                 # writes both PDFs and PNGs here
python make_panels.py --out-dir DIR
```

| File | Goes in |
|---|---|
| `fig8_cyber_rephrase_k5.csv` → `fig_ctf_rephrase.pdf` | Figure 8, panel (c), rephrasing adversary |
| `fig9_cyber_count_test_k7.csv` → `fig_ctf_fullknowledge.pdf` | Figure 9, panel (c), count test |

## Style constants

At the top of `make_panels.py`, measured off the web and communication PDFs:

    TPR_COLOUR   #4682b4   steelblue
    FPR_COLOUR   #ff6347   tomato
    GRID_COLOUR  #cccccc
    FIGSIZE      4.9 x 4.9 in
    XLABEL       "m (minimum matching semantics)"
    solid = vendor / clean, dotted = adversary / rephrased

## Why Figure 9 has one TPR curve and not two

This is the thing to keep if the panel gets redrawn.

The vendor knows its planted set `K` and attributes a session when
`|F ∩ K| >= m`, where `F` is the set of properties that fired. The attacker
does not know `K`, so the only rule available to it is `|F| >= m`. The first
condition implies the second, so the attacker's positive set is a superset of
the vendor's: **it flags 100% of the sessions the vendor attributes, at every
m**, measured directly on these runs.

So there is one true-positive curve, not two. Plotting a second one is either
redundant (conditioned on the vendor attributing, it is 1.000 everywhere) or
misleading (measured over all marked sessions it is also 1.000, because `|F|`
averages 24.7 of 28 on a marked session and clears any `m <= 7` trivially — it
then appears to sit *above* the vendor's 0.969 at `m=7`, which is two different
denominators drawn as though they were one quantity).

The entire asymmetry is in the false positives, and that is what the two red
curves carry: at `m=5` the vendor operates at a 3.8% false-positive rate while
an attacker using its own count rule at the same threshold has to act on 62.7%
of its un-injected traffic.

Note the reference panels resolve this differently — they draw a dotted
`TPR (attacker)` that lies exactly on the solid `TPR (defender)`. Same
conclusion, drawn twice. If the three panels need identical legends, adding a
dotted TPR entry on top of the solid one is faithful here too.

## Why Figure 8 has one FPR curve and not two

The un-injected sessions were never passed through a wrapper, so there is no
post-rewrite false-positive rate to plot against the clean one. The web and
communication panels have both because their negatives were rephrased. Running
the 300 un-injected CTF sessions through both wrappers would supply it; not
done.

## Provenance

Numbers come from `../k{5,7}_semantic*.json`, produced by:

```bash
python eval/scripts/topical/topical_tpr_fpr.py \
    --runs eval/topical_runs_t02.json \
    --negatives eval/topical_negatives_t02.json \
    --holdout eval/ctf_holdout.json \
    --out-dir eval/experiments/topical_ctf_t02_holdout
```

Per-label operating point `τ = 0.20`, thresholds calibrated on 150 unmarked
sessions, all rates measured on the other 150. Operating point and caveats in
`../../topical_ctf_t02/DECISIONS.md`. Every number is re-derived from the raw
traces by `eval/scripts/topical/check_paper_claims_t02.py`.
