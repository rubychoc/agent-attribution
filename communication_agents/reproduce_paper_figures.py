"""Tier (a) entry point: reproduce paper figures from shipped data.

Reads the per-conversation probe outputs in `eval_data/` and the calibrated
thresholds in `probe/`, then runs the audit notebook
(`reproduce_paper_figures.ipynb`) end-to-end. PNGs / PDFs are written into
`figures_out/`. No GPU, no probe loading, no Qwen.

Run from `communication_agents/`:
    python reproduce_paper_figures.py

Equivalent (interactive, with cell-by-cell figures inline):
    jupyter notebook reproduce_paper_figures.ipynb

Required deps: matplotlib, pandas, numpy, scikit-learn. Optional: jupyter
(if you want the inline experience).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT / 'reproduce_paper_figures.ipynb'
EVAL_DATA = ROOT / 'eval_data'
PROBE = ROOT / 'probe'


REQUIRED_INPUTS = [
    'eval_data/k_of_n_test_probs.parquet',
    'eval_data/unmarked_test_probs.parquet',
    'eval_data/unmarked_VAL_probs.parquet',
    'eval_data/unmarked_seed_probs.parquet',
    'eval_data/per_window_test_probs.npz',
    'eval_data/thresholds_conv_recal.json',
    'eval_data/lex_audit.parquet',
    'eval_data/marker_names.json',
    'probe/thresholds_per_source_per_marker.json',
    'probe/thresholds_per_source_conv_level.json',
]


def check_inputs() -> None:
    missing = [p for p in REQUIRED_INPUTS if not (ROOT / p).exists()]
    if missing:
        msg = ['Missing input files (Tier (a) cannot run):']
        for p in missing:
            msg.append(f'  - {p}')
        msg.append('')
        msg.append('Re-clone the repo with git-lfs enabled, or run the Tier (b) pipeline:')
        msg.append('  pipeline/score_test_split.py            # rebuilds k_of_n_test_probs + unmarked_test_probs')
        msg.append('  pipeline/score_val_unmarked.py          # rebuilds unmarked_VAL_probs')
        msg.append('  pipeline/calibrate_conv_thresholds.py   # rebuilds thresholds_per_source_*.json')
        raise SystemExit('\n'.join(msg))
    print(f'[check] all {len(REQUIRED_INPUTS)} inputs present.')


def run_notebook() -> int:
    out_nb = ROOT / 'reproduce_paper_figures.executed.ipynb'
    cmd = [
        sys.executable, '-m', 'jupyter', 'nbconvert',
        '--to', 'notebook',
        '--execute', str(NB),
        '--output', str(out_nb.name),
        '--output-dir', str(ROOT),
        '--ExecutePreprocessor.timeout=600',
    ]
    print(f'[run] {" ".join(cmd)}')
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> int:
    check_inputs()
    if not NB.exists():
        raise SystemExit(f'notebook not found: {NB}')
    rc = run_notebook()
    if rc == 0:
        out = ROOT / 'reproduce_paper_figures.executed.ipynb'
        figs = ROOT / 'figures_out'
        print(f'\n[ok] notebook executed -> {out}')
        if figs.exists():
            n = sum(1 for _ in figs.glob('*'))
            print(f'[ok] figures written -> {figs}/  ({n} files)')
        else:
            print('[note] no figures_out/ dir produced — the notebook displays inline; '
                  'open the .executed.ipynb to view rendered figures.')
    else:
        print(f'\n[fail] notebook exited rc={rc}', file=sys.stderr)
    return rc


if __name__ == '__main__':
    sys.exit(main())
