#!/usr/bin/env python3
"""Defender-side figures for the mapping-attack experiment.

fig 1  achievable frontier: true vs false attribution rate, with and without attack
fig 2  every operating point: true attribution rate and its false-attribution cost

Terminology (consistent across all figures and the paper):
  marked document    a document carrying key K
  unmarked document  a document carrying no key (190,000 held out for calibration)
  true attribution   a marked document attributed to its own key K
  false attribution  an unmarked document attributed to some key
  m                  markers of the key that must fire for attribution
"""
import csv, glob
from pathlib import Path
import numpy as np
from scipy.stats import hypergeom
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcdefaults()

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCORES = REPO / 'data' / 'scores'
CLEAN = REPO / 'data' / 'clean'
OUT  = REPO / 'results' / 'figures'; OUT.mkdir(parents=True, exist_ok=True)

FS_TITLE, FS_LABEL, FS_TICK, FS_LEG = 9, 9, 7, 7
mpl.rcParams.update({'font.family': 'serif', 'pdf.fonttype': 42, 'ps.fonttype': 42})
C_NOATT, C_ATT = '#1F6FB4', '#E04A2F'
RAMP = {0.001: '#A7CBE6', 0.005: '#4C93C3', 0.01: '#12507F'}
LBL  = {0.001: r'$10^{-3}$', 0.005: r'$5\times10^{-3}$', 0.01: r'$10^{-2}$'}
KS, NM = (3, 5, 9), 30

cal = np.concatenate([np.load(f, allow_pickle=True)['docmax']
                      for f in sorted(glob.glob(str(CLEAN / 'clean_shard*.npz')))])
cat = lambda pat, f: np.concatenate([np.load(x, allow_pickle=True)[f] for x in sorted(glob.glob(pat))])


def sweep(k, fprs):
    """-> (per-marker calibration, m, false attribution rate, true attribution: no attack, attacked)"""
    Pk = cat(str(SCORES / f'mapped_k{k}_shard*.npz'), 'planted')
    Dm = cat(str(SCORES / f'mapped_k{k}_shard*.npz'), 'docmax')
    Ds = cat(str(SCORES / f'seeded_k{k}_shard*.npz'), 'docmax')[:len(Dm)]
    out = []
    for fpr in fprs:
        thr = np.nextafter(np.quantile(cal, 1 - fpr, axis=0), np.inf)
        c   = (cal >= thr).sum(1)
        na, at = ((Ds >= thr) & Pk).sum(1), ((Dm >= thr) & Pk).sum(1)
        for m in range(1, k + 1):
            out.append((fpr, m, float(hypergeom.sf(m - 1, NM, c, k).mean()),
                        float((na >= m).mean()), float((at >= m).mean())))
    return out


DATA  = {k: sweep(k, np.geomspace(1e-4, 0.25, 44)) for k in KS}
NAMED = {k: sweep(k, [0.001, 0.005, 0.01]) for k in KS}

with open(REPO / 'results' / 'DEFENDER_OPERATING_POINTS.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['k', 'per_marker_fpr', 'm', 'false_attribution_rate',
                'true_attribution_no_attack', 'true_attribution_under_attack'])
    for k in KS:
        for fpr, m, q, a, b in NAMED[k]:
            w.writerow([k, fpr, m, f'{q:.3e}', round(a, 5), round(b, 5)])


def axis(ax, k, ylabel):
    ax.tick_params(axis='both', labelsize=FS_TICK)
    ax.grid(True, lw=0.4, color='0.88', zorder=0); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL)


# ------------------------------------------------------------------- figure 1
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), sharey=True)
for i, k in enumerate(KS):
    ax = axes[i]
    grid = np.geomspace(1e-6, 1.0, 260)
    for idx, col, lab, ls in ((3, C_NOATT, 'no attack', '-'), (4, C_ATT, 'under mapping attack', '--')):
        y = [max([p[idx] for p in DATA[k] if p[2] <= g], default=np.nan) for g in grid]
        ax.plot(grid, y, lw=1.4, ls=ls, color=col, label=lab, zorder=3)
    ax.set_xscale('log'); ax.set_xlim(1e-6, 1); ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_xticks([1e-6, 1e-4, 1e-2, 1])
    ax.set_title(f'$k = {k}$', fontsize=FS_TITLE)
    ax.set_xlabel('false attribution rate', fontsize=FS_LABEL)
    axis(ax, k, 'true attribution rate' if i == 0 else '')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.055), ncol=2,
           fontsize=FS_LEG, frameon=False, handlelength=2.8, columnspacing=2.4)
plt.tight_layout(); plt.subplots_adjust(bottom=0.32, top=0.90)
for e in ('pdf', 'png'):
    fig.savefig(OUT / f'defender_frontier.{e}', bbox_inches='tight', dpi=200)
plt.close(fig)

# ------------------------------------------------------------------- figure 2
fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.95))
for i, k in enumerate(KS):
    top, bot = axes[0][i], axes[1][i]
    for fpr in (0.001, 0.005, 0.01):
        pts = [p for p in NAMED[k] if p[0] == fpr]
        ms  = [p[1] for p in pts]
        top.plot(ms, [p[3] for p in pts], lw=1.0, ls='-', marker='o', ms=2.6, color=RAMP[fpr], zorder=3)
        top.plot(ms, [p[4] for p in pts], lw=1.0, ls=':', marker='s', ms=2.6, color=RAMP[fpr], zorder=3)
        bot.plot(ms, [p[2] for p in pts], lw=1.0, ls='-', marker='D', ms=2.4, color=RAMP[fpr], zorder=3)
    for ax in (top, bot):
        ax.set_xticks(range(1, k + 1)); ax.set_xlim(0.6, k + 0.4)
    top.set_ylim(-0.03, 1.05); top.set_yticks([0, .25, .5, .75, 1.0])
    top.set_title(f'$k = {k}$', fontsize=FS_TITLE)
    bot.set_yscale('log'); bot.set_ylim(1e-8, 1.5); bot.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
    bot.set_xlabel('$m$   (markers required)', fontsize=FS_LABEL)
    axis(top, k, 'true attribution rate' if i == 0 else '')
    axis(bot, k, 'false attribution rate' if i == 0 else '')

cal_h = [Line2D([], [], color=RAMP[f], lw=1.4) for f in (0.001, 0.005, 0.01)]
con_h = [Line2D([], [], color='0.35', lw=1.2, ls='-',  marker='o', ms=3),
         Line2D([], [], color='0.35', lw=1.2, ls=':', marker='s', ms=3)]
l1 = fig.legend(cal_h, [LBL[f] for f in (0.001, 0.005, 0.01)], title='per-marker calibration',
                loc='upper center', bbox_to_anchor=(0.30, 0.085), ncol=3, fontsize=FS_LEG,
                title_fontsize=FS_LEG, frameon=False, handlelength=2.2, columnspacing=1.4)
fig.legend(con_h, ['no attack', 'under mapping attack'], title='condition',
           loc='upper center', bbox_to_anchor=(0.74, 0.085), ncol=2, fontsize=FS_LEG,
           title_fontsize=FS_LEG, frameon=False, handlelength=2.4, columnspacing=1.4)
fig.add_artist(l1)
plt.tight_layout(); plt.subplots_adjust(bottom=0.24, hspace=0.45)
for e in ('pdf', 'png'):
    fig.savefig(OUT / f'defender_operating_points.{e}', bbox_inches='tight', dpi=200)
plt.close(fig)
print('wrote defender_frontier and defender_operating_points (pdf+png)')
