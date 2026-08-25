# data/ — heavy artifacts (downloaded from the artifact drive)

The code in this repository expects the heavy data under `data/`, laid out as
below. Download the archives from the artifact drive (link in the top-level
`README.md`) and unpack them here. Nothing in `data/` is tracked by git.

```
data/
  scores/    per-conversation probe outputs (.npz)         ~1.4 GB
             seeded_k{3,5,9}_shard*.npz      (benign)
             rephrased_k{3,5,9}_shard*.npz   (no-knowledge paraphrase)
             mapped_k{3,5,9}_shard*.npz      (1:1 mapping)
  texts/     conversations (.json)                          ~4.3 GB
             seeded_k*.json / rephrased_k*.json / mapped_k*.json
             unmapped/  mapped_k9_shard*.json  (round-trip inverse)
  clean/     clean calibration shards clean_shard*.npz      ~0.6 GB
  base/      base conversations for tier (c)                (benign_v2)
             shards/  benign_v2_shard*.json
```

Also download the detector checkpoint into `../probe/best_rnn_model.pth`.

- **Tier (a)** (no GPU) needs `scores/` and `clean/`.
- **Tier (b)** (GPU) additionally needs `texts/` and the `probe/` checkpoint.
- **Tier (c)** (GPU) additionally needs `base/`.
