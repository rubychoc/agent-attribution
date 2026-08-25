#!/usr/bin/env python3
"""Publication figures at 180,000 seeded documents per k.

Same layout and encoding as verify_final/figures.py, so the two are directly
comparable; only the underlying sample size changes (106 -> 180,000 per k).

  fig1_clean_fpr_<thr>   clean negative set, FPR only, both sides
  fig2_attacker_<thr>    attacker: TPR and misattribution by m, subplot per k
  fig3_defender_<thr>    defender: same layout
  fig4_combined_<thr>    both sides overlaid on the seeded set

ENCODING
  colour      role    -- defender blue, attacker orange
  line style  metric  -- solid = TPR, dashed = FPR (misattribution)
  lightness   k       -- figure 1 only

  python figures_180k.py
"""
import csv, argparse
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KS = [3, 5, 9]
SURFACE = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; GRID = '#dcdbd6'
C_DEF = '#2a78d6'; C_ATT = '#eb6834'
K_RAMP = {3: '#86b6ef', 5: '#2a78d6', 9: '#0d366b'}
FLOOR = 8e-5


def style(s=11):
    plt.rcParams.update({
        'font.size': s, 'axes.labelsize': s, 'axes.titlesize': s,
        'xtick.labelsize': s - 1, 'ytick.labelsize': s - 1,
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'text.color': INK, 'axes.labelcolor': INK2,
        'xtick.color': INK2, 'ytick.color': INK2})


def axis(ax):
    ax.grid(True, which='major', color=GRID, lw=.7, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.set_yscale('log'); ax.set_ylim(FLOOR * .6, 300)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    ax.set_yticklabels(['0.0001', '0.001', '0.01', '0.1', '1', '10', '100'])


def save(fig, out):
    for e in ('png', 'pdf'):
        fig.savefig(f'{out}.{e}', dpi=300, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


def fig1(rows, tgt, out):
    style(11)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    a = sorted({int(x['m']): x for x in rows if int(x['k']) == 9}.items())
    ax.plot([m for m, _ in a],
            [max(float(x['clean_fpr_attacker']) * 100, FLOOR) for _, x in a],
            '-s', lw=2.2, ms=6, color=C_ATT, mec=SURFACE, mew=1.2, zorder=10,
            label='Attacker')
    for k in KS:
        r = sorted([x for x in rows if int(x['k']) == k], key=lambda x: int(x['m']))
        ax.plot([int(x['m']) for x in r],
                [max(float(x['clean_fpr_defender']) * 100, FLOOR) for x in r],
                '-o', lw=1.8, ms=5, color=K_RAMP[k], mec=SURFACE, mew=1.1,
                zorder=3 + k, label=f'Defender, $k$ = {k}')
    ax.set_xticks(range(1, 10)); axis(ax)
    ax.legend(frameon=False, fontsize=9, loc='upper right', ncol=2,
              handlelength=1.6, columnspacing=1.2)
    ax.set_xlabel('$m$   markers required')
    ax.set_ylabel('False positive rate  (%)')
    n = int(rows[0]['n_clean'])
    ax.set_title(f'False positive rate on clean documents '
                 f'($N$ = {n:,}, threshold {tgt})', loc='left', pad=8)
    save(fig, out)


def fig_role(rows, side, tgt, out):
    col = C_DEF if side == 'defender' else C_ATT
    by_k = defaultdict(list)
    for x in rows:
        by_k[int(x['k'])].append(x)
    style(10)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.995, top=.78, bottom=.19, wspace=.10)
    for ax, k in zip(axes, KS):
        r = sorted(by_k[k], key=lambda x: int(x['m']))
        ms = [int(x['m']) for x in r]
        tp = [max(float(x[f'seeded_tpr_{side}']) * 100, FLOOR) for x in r]
        fp = [max(float(x[f'seeded_fpr_{side}']) * 100, FLOOR) for x in r]
        ax.plot(ms, tp, '-o', lw=3.2, ms=6, color=col, mec=SURFACE, mew=1.1, zorder=5)
        ax.plot(ms, fp, '--', lw=1.5, color=SURFACE, zorder=6)
        ax.plot(ms, fp, '--s', lw=1.5, ms=4, color=col, mec=SURFACE, mew=.9, zorder=7)
        ax.set_xticks(ms); ax.set_xlim(min(ms) - .4, max(ms) + .4)
        axis(ax)
        ax.set_title(f'$k$ = {k}', loc='left', pad=6)
        ax.set_xlabel('$m$')
    axes[0].set_ylabel('Rate  (%)')
    coincide = all(abs(float(x[f'seeded_tpr_{side}']) - float(x[f'seeded_fpr_{side}'])) < 1e-12
                   for x in rows)
    axes[0].legend(handles=[
        Line2D([], [], color=col, lw=3.2, marker='o', ms=6, label='TPR'),
        Line2D([], [], color=col, lw=1.5, ls='--', marker='s', ms=4,
               label='FPR (identical to TPR)' if coincide else 'FPR')],
        frameon=False, fontsize=9, loc='lower left', handlelength=1.8)
    name = 'Defender' if side == 'defender' else 'Attacker'
    rule = ('counts only the $k$ markers of its key' if side == 'defender'
            else 'counts all 30 markers')
    n = int(rows[0]['n_seeded'])
    fig.suptitle(f'{name} — {rule}.  TPR: documents carrying the key '
                 f'($N$ = {n:,} per $k$). FPR: documents carrying a different key.  '
                 f'Threshold {tgt}.', x=.075, y=.955, ha='left', fontsize=10.5)
    save(fig, out)


def fig4(rows, tgt, out):
    by_k = defaultdict(list)
    for x in rows:
        by_k[int(x['k'])].append(x)
    style(10)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    fig.subplots_adjust(left=.075, right=.995, top=.70, bottom=.175, wspace=.10)
    for ax, k in zip(axes, KS):
        r = sorted(by_k[k], key=lambda x: int(x['m']))
        ms = [int(x['m']) for x in r]
        for side, col in (('defender', C_DEF), ('attacker', C_ATT)):
            tp = [max(float(x[f'seeded_tpr_{side}']) * 100, FLOOR) for x in r]
            mi = [max(float(x[f'seeded_fpr_{side}']) * 100, FLOOR) for x in r]
            ax.plot(ms, tp, '-o', lw=2.8, ms=6, color=col, mec=SURFACE, mew=1.1, zorder=6)
            ax.plot(ms, mi, '--', lw=1.5, color=SURFACE, zorder=7)
            ax.plot(ms, mi, '--s', lw=1.5, ms=4.5, color=col, mec=SURFACE, mew=.9, zorder=8)
        ax.set_xticks(ms); ax.set_xlim(min(ms) - .4, max(ms) + .4)
        axis(ax)
        ax.set_title(f'$k$ = {k}', loc='left', pad=6)
        ax.set_xlabel('$m$')
    axes[0].set_ylabel('Rate  (%)')
    fig.legend(handles=[
        Line2D([], [], color=C_DEF, lw=2.8, marker='o', ms=6, label='Defender TPR'),
        Line2D([], [], color=C_DEF, lw=1.5, ls='--', marker='s', ms=4.5,
               label='Defender FPR (misattribution)'),
        Line2D([], [], color=C_ATT, lw=2.8, marker='o', ms=6, label='Attacker TPR'),
        Line2D([], [], color=C_ATT, lw=1.5, ls='--', marker='s', ms=4.5,
               label='Attacker FPR (= TPR)')],
        frameon=False, fontsize=8.5, ncol=4, loc='upper left',
        bbox_to_anchor=(.075, .90), handlelength=1.9, columnspacing=1.1,
        handletextpad=.45)
    n = int(rows[0]['n_seeded'])
    fig.suptitle(f'Seeded documents ($N$ = {n:,} per $k$).   TPR: carrying the queried '
                 f'key.   FPR: carrying a different key.   Threshold {tgt}.',
                 x=.075, y=.975, ha='left', fontsize=10.5)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(REPO / 'results' / 'EVAL_180K.csv'))
    ap.add_argument('--outdir', default=str(REPO / 'results' / 'figures'))
    a = ap.parse_args()
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    R = list(csv.DictReader(open(a.data)))
    for tgt in sorted({float(r['threshold']) for r in R}):
        rr = [r for r in R if abs(float(r['threshold']) - tgt) < 1e-12]
        tag = f'{tgt:g}'.replace('.', 'p')
        fig1(rr, f'{tgt:g}', f'{a.outdir}/fig1_clean_fpr_{tag}')
        fig_role(rr, 'attacker', f'{tgt:g}', f'{a.outdir}/fig2_attacker_{tag}')
        fig_role(rr, 'defender', f'{tgt:g}', f'{a.outdir}/fig3_defender_{tag}')
        fig4(rr, f'{tgt:g}', f'{a.outdir}/fig4_combined_{tag}')
        print(f'  threshold {tgt:g}: 4 figures')


if __name__ == '__main__':
    main()
