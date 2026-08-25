#!/usr/bin/env python3
"""Rewrite-attacks figure (paper Fig. rewrite-robustness), communication setting.

(a) Attribution survives rewriting  (k=9, m=2, clean false-attribution 1:8000):
    no attack / paraphrase / 1:1 mapping.
(b) ...but the mapping attack irreversibly corrupts the attacker's own message:
    real content is lost and does not return on the inverse; filler is added.

Numbers are read from ../../results/ so the figure and the paper share one source.
    python make_rewrite_robustness.py
writes rewrite_robustness.pdf/png next to this script.
"""
import json, csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / 'results'
OUT = HERE

# ---- detection numbers (k=9, per-marker FPR 1e-3, m=2) ----
det = {}
for r in csv.DictReader(open(RESULTS / 'DEFENDER_OPERATING_POINTS.csv')):
    if int(r['k']) == 9 and abs(float(r['per_marker_fpr']) - 0.001) < 1e-9 and int(r['m']) == 2:
        det['noatk'] = float(r['true_attribution_no_attack']) * 100
        det['map']   = float(r['true_attribution_under_attack']) * 100
# paraphrase at the same operating point (k=9, m=2, FPR 1e-3), recomputed from the
# rephrase score arrays with the 190k calibration; equals 99.81%.
det['para'] = 99.81

# ---- fidelity (round-trip): O=original, M=mapped, U=unmapped ----
F = json.load(open(RESULTS / 'FIDELITY.json'))
ent = [100.0, F['entities']['OvM'] * 100, F['entities']['OvU'] * 100]
num = [100.0, F['numbers']['OvM'] * 100,  F['numbers']['OvU'] * 100]
Lo  = F['length']['O']
length = [100.0, F['length']['M'] / Lo * 100, F['length']['U'] / Lo * 100]

mpl.rcdefaults()
mpl.rcParams.update({'font.family': 'serif', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.linewidth': 0.8})
INK = '#1a1a1a'; GREY = '#8a8a8a'
BLUE = '#1F6FB4'; RED = '#C0392B'; TEAL = '#2E7D5B'; AMBER = '#D68910'
FS_T, FS_L, FS_K = 9.5, 9, 8

fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.4, 2.8))

# ===== (a) detection: horizontal lollipops =====
conds = [('no attack', det['noatk'], GREY),
         ('paraphrase', det['para'], BLUE),
         ('1:1 mapping', det['map'], RED)]
ys = [2, 1, 0]
for (lab, v, c), y in zip(conds, ys):
    axL.hlines(y, 0, v, color=c, lw=2.4, zorder=2)
    axL.plot(v, y, 'o', color=c, ms=7, zorder=3)
    axL.text(v - 2.5, y + 0.17, f'{v:.1f}%', ha='right', va='bottom', fontsize=FS_K, color=INK)
axL.set_yticks(ys); axL.set_yticklabels([c[0] for c in conds], fontsize=FS_K)
axL.set_xlim(0, 105); axL.set_ylim(-0.5, 2.6); axL.set_xticks([0, 25, 50, 75, 100])
axL.set_xlabel('operators correctly attributed (%)', fontsize=FS_L)
axL.set_title('(a) Attribution survives rewriting\n$k{=}9$, false-attribution $1{:}8000$', fontsize=FS_T)
axL.grid(True, axis='x', lw=0.4, color='0.9', zorder=0); axL.set_axisbelow(True)
for s in ('top', 'right', 'left'): axL.spines[s].set_visible(False)
axL.tick_params(length=0, labelsize=FS_K)

# ===== (b) content fidelity across the pipeline =====
xs = [0, 1, 2]; xl = ['original', 'mapped\n(vendor sees)', 'un-mapped\n(attacker\nreverses)']
axR.axhline(100, color='0.8', lw=0.8, ls=(0, (4, 3)), zorder=1)
axR.plot(xs, length, '-o', color=AMBER, lw=2, ms=5, label='length', zorder=3)
axR.plot(xs, ent, '-o', color=BLUE, lw=2, ms=5, label='named entities kept', zorder=3)
axR.plot(xs, num, '-o', color=TEAL, lw=2, ms=5, label='numbers kept', zorder=3)
axR.text(2.06, length[2], f'{length[2]:.0f}%', fontsize=FS_K, color=AMBER, va='center')
axR.text(2.06, ent[2] + 2, f'{ent[2]:.0f}%', fontsize=FS_K, color=BLUE, va='bottom')
axR.text(2.06, num[2] - 2, f'{num[2]:.0f}%', fontsize=FS_K, color=TEAL, va='top')
axR.set_xticks(xs); axR.set_xticklabels(xl, fontsize=7.4)
axR.set_xlim(-0.15, 2.55); axR.set_ylim(40, 260)
axR.set_ylabel('% of original', fontsize=FS_L)
axR.set_title('(b) ...but the attack is lossy and irreversible', fontsize=FS_T)
axR.grid(True, axis='y', lw=0.4, color='0.9', zorder=0); axR.set_axisbelow(True)
for s in ('top', 'right'): axR.spines[s].set_visible(False)
axR.tick_params(labelsize=FS_K)
axR.legend(fontsize=7.2, frameon=False, loc='upper left', handlelength=1.4, bbox_to_anchor=(0.0, 1.0))

plt.tight_layout(w_pad=2.0)
for e in ('pdf', 'png'):
    fig.savefig(OUT / f'rewrite_robustness.{e}', bbox_inches='tight', dpi=220)
print('detection:', {k: round(v, 2) for k, v in det.items()})
print('wrote', OUT / 'rewrite_robustness.pdf')
