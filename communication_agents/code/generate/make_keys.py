#!/usr/bin/env python3
"""Build the key tables. Run once; every generation shard reads the result.

A key is the set of k markers inserted into a document. Base document i is
assigned key (i mod n_keys), which spreads documents evenly and deterministically.

  k=3   all 4,060 keys -- C(30,3) is small enough to enumerate exhaustively
  k=5   5,000 sampled from C(30,5) = 142,506
  k=9   5,000 sampled from C(30,9) = 14,307,150

Sampling is seeded, so the tables are reproducible from this file alone.

  python make_keys.py
"""
import json, random, itertools, argparse
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBES = HERE.parents[1] / 'probe'
N_KEYS = {3: None, 5: 5000, 9: 5000}      # None -> exhaustive
SEED = 20260729


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE.parents[1] / 'keys'))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    markers = json.load(open(PROBES / 'marker_names.json'))
    assert len(markers) == 30, f'expected 30 markers, got {len(markers)}'
    idx = list(range(30))

    for k, want in N_KEYS.items():
        space = comb(30, k)
        if want is None or want >= space:
            keys = [sorted(c) for c in itertools.combinations(idx, k)]
            how = f'exhaustive ({space:,} possible)'
        else:
            rng = random.Random(SEED + k)
            seen, keys = set(), []
            while len(keys) < want:
                c = tuple(sorted(rng.sample(idx, k)))
                if c not in seen:
                    seen.add(c); keys.append(list(c))
            keys.sort()
            how = f'{want:,} sampled from {space:,} (seed {SEED + k})'

        # every key must be distinct and the right size
        assert len({tuple(x) for x in keys}) == len(keys)
        assert all(len(x) == k and len(set(x)) == k for x in keys)

        payload = dict(k=k, n_keys=len(keys), key_space=space, seed=SEED + k,
                       selection=how, markers=markers,
                       keys=keys,
                       key_names=[[markers[j] for j in key] for key in keys])
        p = out / f'keys_k{k}.json'
        json.dump(payload, open(p, 'w'))
        # mean pairwise overlap, on a sample -- the quantity that drives misattribution
        rng = random.Random(0)
        pairs = [(rng.randrange(len(keys)), rng.randrange(len(keys))) for _ in range(20000)]
        ov = [len(set(keys[i]) & set(keys[j])) for i, j in pairs if i != j]
        print(f'k={k}: {len(keys):,} keys, {how}')
        print(f'      mean pairwise overlap {sum(ov)/len(ov):.2f} '
              f'(expected {k*k/30:.2f})  -> {p}')


if __name__ == '__main__':
    main()
