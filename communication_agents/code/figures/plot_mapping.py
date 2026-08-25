#!/usr/bin/env python3
"""Figures for the mapping-attack experiment (seeded_180k, 36 shards, n=180k).

fig1: attribution rate vs m, per k, at the main operating point (FPR 5e-3)
fig2: threshold sensitivity of the attack's evasion rate (FPR 1e-3 / 5e-3 / 1e-2)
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
LS_BASE, LS_ADV = '-', ':'
KS = (3, 5, 9)


def load(path):
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(path))]
    return {k: sorted([r for r in rows if r['k'] == k], key=lambda r: r['m']) for k in KS}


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
        ax.set_ylabel('attribution rate', fontsize=FS_LABEL)


# ---------------------------------------------------------------- fig 1
D = load(RES / 'EVAL_MAPPING_cal190k_fpr0005.csv')
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), sharey=True)
for i, k in enumerate(KS):
    ax, rs = axes[i], D[k]
    m = [r['m'] for r in rs]
    ax.plot(m, [r['benign_tpr_K'] for r in rs], marker='o', lw=1.0, ms=2.8,
            ls=LS_BASE, color=C_TPR, label='correct key $K$, no attack', zorder=3)
    ax.plot(m, [r['evasion_tpr_K'] for r in rs], marker='s', lw=1.0, ms=2.8,
            ls=LS_ADV, color=C_TPR, label='correct key $K$, under attack', zorder=3)
    ax.plot(m, [r['displacement_tpr_sigmaK'] for r in rs], marker='v', lw=1.0, ms=2.8,
            ls=LS_ADV, color=C_FPR, label=r'wrong key $\sigma(K)$, under attack', zorder=3)
    style(ax, k, i == 0, i == 1)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.035), ncol=3,
           fontsize=FS_LEG, frameon=False, handlelength=2.6, columnspacing=1.6)
plt.tight_layout()
plt.subplots_adjust(bottom=0.26, top=0.92)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'mapping_attack_curves.{ext}', bbox_inches='tight', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- fig 2
THR = [('EVAL_MAPPING_cal190k_fpr0001.csv', r'$10^{-3}$', '#A7CBE6'),
       ('EVAL_MAPPING_cal190k_fpr0005.csv', r'$5\times10^{-3}$', '#4C93C3'),
       ('EVAL_MAPPING_cal190k_fpr001.csv',  r'$10^{-2}$', '#12507F')]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), sharey=True)
for i, k in enumerate(KS):
    ax = axes[i]
    for fn, lab, col in THR:
        rs = load(RES / fn)[k]
        ax.plot([r['m'] for r in rs], [r['evasion_tpr_K'] for r in rs],
                marker='s', lw=1.0, ms=2.8, ls=LS_ADV, color=col,
                label=lab, zorder=3)
    style(ax, k, i == 0, i == 1)
    if i == 0:
        ax.set_ylabel('true attribution rate\nunder attack', fontsize=FS_LABEL)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.035), ncol=3,
           fontsize=FS_LEG, frameon=False, handlelength=2.6, columnspacing=1.6)
plt.tight_layout()
plt.subplots_adjust(bottom=0.26, top=0.92)
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'mapping_attack_threshold_sensitivity.{ext}', bbox_inches='tight', dpi=200)
plt.close(fig)
print('wrote:')
for f in sorted(OUT.iterdir()):
    print('  ', f)
