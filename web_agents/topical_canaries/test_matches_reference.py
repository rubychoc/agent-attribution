#!/usr/bin/env python3
"""Check score_docs.py against Ruby's `eval_modernbert_chunks.py`.

His evaluator is the authority on this checkpoint. Our scorer exists only
because it shards cleanly across jobs and writes compact .npy instead of a
200MB JSON, so it has to produce the same numbers.

Two things here are easy to get subtly wrong and are what this catches:

  chunk boundaries   he splits into the *fewest evenly-sized* windows
                     (a 20k-token doc -> 3 x ~6.7k), not 8192 + 8192 + remainder
  special tokens     added once to the whole document, then sliced, so only the
                     first chunk opens with [CLS] — and the pool reads position
                     0 of every chunk

Setup (his scripts expect a repo layout, and semantics.py fails at import
without it):

    S=/home/lenga/.cache/topical_rubyeval
    D=/mnt/new_groups/yisroel_dtgroup/Users/rubencho/eyal_new_model
    mkdir -p $S/web_agents/semantic_canaries $S/web_agents/datasets
    cp $D/*.py $S/web_agents/semantic_canaries/
    cp $D/semantic_canaries_topical.json $S/web_agents/datasets/

    python build_sample.py                      # see --sample below
    cd $S/web_agents/semantic_canaries
    python eval_modernbert_chunks.py --checkpoint $D/.../best_model.pt \\
        --input_file $S/sample.json --max_chunks 6 --fpr_target 0.01 \\
        --threshold_file $D/.../threshold_sweep.json --output $S/ruby_out.json
    cd -
    python score_docs.py $S/sample.json --out $S/mine
    python test_matches_reference.py --sample-dir $S
"""
import argparse
import json
from pathlib import Path

import numpy as np

import labels as L


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-dir", type=Path,
                    default=Path("/home/lenga/.cache/topical_rubyeval"))
    ap.add_argument("--fpr-target", type=float, default=0.01)
    args = ap.parse_args()

    reference = json.loads((args.sample_dir / "ruby_out.json").read_text())["predictions"]
    mine = np.load(args.sample_dir / "mine.npy").astype(np.float32)
    ids = json.loads((args.sample_dir / "mine.ids.json").read_text())

    by_id = {p["doc_id"]: p for p in reference}
    ref = np.array(
        [[by_id[i]["probabilities"][label] for label in L.LABELS] for i in ids],
        dtype=np.float32,
    )

    # His JSON rounds probabilities to 4 dp, which is the floor on agreement.
    delta = np.abs(mine - ref)
    thr = np.array(L.thresholds(args.fpr_target), dtype=np.float32)[None, :]
    flips = int(((mine >= thr) != (ref >= thr)).sum())

    print(f"docs compared        {len(ids)}")
    print(f"max abs diff         {delta.max():.5f}")
    print(f"mean abs diff        {delta.mean():.6f}")
    print(f"fired-label flips    {flips} / {delta.size}")

    mine_sets = [set(np.array(L.LABELS)[mine[i] >= thr[0]]) for i in range(len(ids))]
    ref_sets = [set(by_id[i]["predicted_semantics"]) for i in ids]
    identical = sum(a == b for a, b in zip(mine_sets, ref_sets))
    print(f"identical fired sets {identical} / {len(ids)}")

    ok = flips == 0 and delta.max() < 1e-2 and identical == len(ids)
    print("\nVERDICT:", "MATCH" if ok else "MISMATCH")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
