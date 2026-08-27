#!/usr/bin/env python3
"""Communication attribution across k under increasing adversary knowledge.

Reproduces Appendix figure `fig:comm-attribution-grid` (app:comm-knowledge):
three panels, one per k in {3, 5, 9}, each sweeping the recovery threshold m
for the three adversary-knowledge levels reported in the paper.

  no adversary            solid   <- EVAL_180K.csv     seeded_tpr_defender
  no-knowledge paraphrase dashed  <- EVAL_REPHRASE.csv seeded_tpr_defender
  partial-knowledge map   dotted  <- EVAL_MAPPING.csv  evasion_tpr_K

All three are read at the paper's operating point: a per-property false-positive
rate of 5e-3 (0.5%) over 180,000 marked and 180,000 unmarked conversations.

Tier (a): needs only the committed CSVs in results/ -- no GPU, no heavy data.
"""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcdefaults()

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RES, OUT = REPO / 'results', REPO / 'results' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

# acmart sigconf: 9pt body, 3.33in column / 7.0in text width
FS_TITLE, FS_LABEL, FS_TICK, FS_LEG = 9, 9, 7, 7
mpl.rcParams.update({'font.family': 'serif', 'pdf.fonttype': 42, 'ps.fonttype': 42})

# House hues (steelblue/tomato family), stepped to pass CVD + 3:1 contrast
C_TPR, C_FPR = '#1F6FB4', '#E04A2F'
KS = (3, 5, 9)
THRESHOLD = 0.005  # the paper's operating point (0.5% per-property FPR)


def load(path, value_col):
    """Rows at the paper's threshold, as {k: [(m, value), ...]} sorted by m."""
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(path))]
    rows = [r for r in rows if abs(r['threshold'] - THRESHOLD) < 1e-12]
    if not rows:
        raise SystemExit(f'{path.name}: no rows at threshold={THRESHOLD}')
    return {k: [(r['m'], r[value_col])
                for r in sorted((r for r in rows if r['k'] == k),
                                key=lambda r: r['m'])]
            for k in KS}


def style(ax, k, first, xlab):
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_xlim(0.6, k + 0.4)
    ax.set_xticks(range(1, k + 1))
    ax.set_title(f'$k = {k}$', fontsize=FS_TITLE)
    if xlab:
        ax.set_xlabel('$m$   (markers required)', fontsize=FS_LABEL)
    ax.tick_params(axis='both', labelsize=FS_TICK)
    ax.grid(True, lw=0.4, color='0.88', zorder=0)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if first:
        ax.set_ylabel('fraction recovered', fontsize=FS_LABEL)


# no attack / paraphrase share a schema; mapping reports the attacked arm
# as evasion_tpr_K (its benign_tpr_K column matches EVAL_180K exactly).
SERIES = [
    ('EVAL_180K.csv',     'seeded_tpr_defender', 'no adversary',
     '-',  'o', C_TPR),
    ('EVAL_REPHRASE.csv', 'seeded_tpr_defender', 'no-knowledge paraphrase',
     '--', 's', C_TPR),
    ('EVAL_MAPPING.csv',  'evasion_tpr_K',       'partial-knowledge mapping',
     ':',  'v', C_FPR),
]

DATA = [(lab, ls, mk, col, load(RES / fn, vc))
        for fn, vc, lab, ls, mk, col in SERIES]

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), sharey=True)
for i, k in enumerate(KS):
    ax = axes[i]
    for lab, ls, mk, col, d in DATA:
        pts = d[k]
        ax.plot([m for m, _ in pts], [v for _, v in pts],
                marker=mk, lw=1.0, ms=2.8, ls=ls, color=col,
                label=lab, zorder=3)
    style(ax, k, i == 0, i == 1)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.035), ncol=3,
           fontsize=FS_LEG, frameon=False, handlelength=2.6, columnspacing=1.6)
plt.tight_layout()
plt.subplots_adjust(bottom=0.26, top=0.92)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'comm_attribution_grid.{ext}', bbox_inches='tight', dpi=200)
plt.close(fig)

# Re-state the values the appendix quotes, so a reviewer can eyeball the
# figure against the prose without opening the CSVs.
mapping = dict(DATA[2][4])
checks = [(9, 2, 0.92), (9, 4, 0.47), (3, 2, 0.20)]
print('wrote:', OUT / 'comm_attribution_grid.pdf')
print('mapping curve vs. values quoted in app:comm-knowledge')
for k, m, quoted in checks:
    got = dict(mapping[k])[m]
    ok = 'ok' if abs(got - quoted) < 0.005 else 'MISMATCH'
    print(f'  k={k} m={m}: {got:.4f}  (paper {quoted:.2f})  {ok}')
