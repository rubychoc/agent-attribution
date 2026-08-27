# data/ — tier-(a) inputs ship here via Git LFS

`scores/` and `clean/` are carried in this repository with Git LFS. Clone with
Git LFS installed (`git lfs install`) and they arrive as real `.npz` files; without
it they arrive as small text pointers and the eval scripts will fail to load them.

```
data/
  scores/    per-conversation probe outputs (.npz)        173 MB   [LFS, in repo]
             seeded_k{3,5,9}_shard*.npz      (benign)
             rephrased_k{3,5,9}_shard*.npz   (no-knowledge paraphrase)
             mapped_k{3,5,9}_shard*.npz      (1:1 mapping)
  clean/     clean calibration shards clean_shard*.npz     17 MB   [LFS, in repo]

  texts/     conversations (.json)                        ~10 GB   [not shipped]
  base/      base conversations for tier (c) (benign_v2)           [not shipped]
```

## What the shards contain

Each `scores/*.npz` holds the arrays the evaluation reads:

| array       | meaning                                                  |
|-------------|----------------------------------------------------------|
| `docmax`    | per-conversation max marker score, shape (docs, 30)       |
| `key_index` | which key (row of `keys/keys_k{K}.json`) the document carries |
| `planted`   | which markers were actually injected, shape (docs, 30)    |
| `doc_ids`, `base_ids` | provenance back to the source conversation      |
| `k`, `markers`, `meta` | universe size, marker names, run metadata      |

The per-turn probability arrays (`turnprobs`, `turn_offsets`) are omitted. They
are used only to *re-derive* `docmax` when re-scoring on a GPU (tier (b)); no
tier-(a) script reads them. Dropping them reduces `scores/` from 1.3 GB to
173 MB and leaves every tier-(a) output bit-identical.

## Tiers

- **Tier (a)** (no GPU) — needs `scores/` and `clean/`. Both ship here.
- **Tier (b)** (GPU) — additionally needs `texts/` and `probe/best_rnn_model.pth`.
  The checkpoint ships via LFS; `texts/` is available from the authors on request.
- **Tier (c)** (GPU) — additionally needs `base/`, available on request.
