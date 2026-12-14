# Vendor-Scale Detector Throughput Benchmarks

Throughput benchmarks supporting Section 6.2 (*Scalability at vendor scale*) of the paper. Both the activation-based classifier (13.0M-parameter 3-layer bidirectional GRU, ~50 MB) and the 28-label ModernBERT-base web detector were timed on datacenter GPUs (NVIDIA H200, B200, B300, and RTX PRO 6000 Blackwell Server Edition).

## Layout

```text
scalability_benchmarks/
├── summarize.py                     # Tier (a): prints summary tables from shipped JSONs (no GPU)
├── activation_probe/
│   ├── bench_classifier_100k.py     # Classifier-only timing across 100k conversations (24.9M tokens)
│   ├── bench_classifier.py          # 2k-conversation batch-size x precision sweep + fp16 agreement
│   ├── bench_probe.py               # Full pipeline (Qwen2.5-7B + GRU) timing & correctness check
│   ├── eval_lmsys_fpr.py            # Qwen2.5-7B layer 11-23 readout extraction helper
│   ├── eval_benign_v2_fpr.py        # Probe loader helper
│   ├── modal_speed.py               # Modal cloud GPU runner (H200 / B200 / B300)
│   ├── requirements.txt             # Pinned package versions from the datacenter GPU runs
│   └── results/                     # Shipped JSON results for H200, B200, and B300
└── modernbert_web/
    ├── web_bench.py                 # ModernBERT-base 28-label benchmark (SDPA vs. FA-2 packed)
    ├── modal_web.py                 # Modal cloud GPU runner (H200 / B200 / RTX PRO 6000)
    └── results/                     # Shipped JSON results for H200, B200, and RTX PRO 6000 Server
```

## Tier (a): Reproduce Summary Tables from Shipped Results (No GPU)

```bash
python3 scalability_benchmarks/summarize.py
```

### Summary of Shipped Results

**Activation-based classifier (classifier-only, fp16):**
- **NVIDIA H200:** `100.8 ns/token` (2k batch-16384 sweep) / `114.6 ns/token` (100k conversations, batch 4096) — `25.2–28.6 GPU-minutes` for 15B tokens (`0.50–0.57 min` on 50 GPUs).
- **NVIDIA B200:** `73.3 ns/token` (2k sweep) / `89.8 ns/token` (100k, batch 4096; `72.0 ns/token` in TF32 batch 16384).
- **NVIDIA B300 SXM6 AC:** `68.8 ns/token` (2k sweep) / `88.2 ns/token` (100k, batch 4096).

**ModernBERT-base web detector (28 labels, FlashAttention-2 with packed sequences, bf16, 2,000 Common Crawl pages):**
- **NVIDIA B200:** `1,193.4 ns/token` (`1.19 µs/token`, `838k tokens/s`) — `298.4 GPU-minutes` for 15B tokens (`5.97 min` on 50 GPUs).
- **NVIDIA H200:** `1,496.6 ns/token` (`1.50 µs/token`, `668k tokens/s`) — `374.2 GPU-minutes` for 15B tokens (`7.48 min` on 50 GPUs).
- **NVIDIA RTX PRO 6000 Blackwell Server:** `1,978.4 ns/token` (`1.98 µs/token`, `506k tokens/s`).

## Tier (b): Re-run GPU Benchmarks

### Activation-Based Classifier

Requires one CUDA GPU (≥40 GB recommended), `Qwen/Qwen2.5-7B-Instruct` from Hugging Face, the shipped checkpoint `models/gavel_topicrnn/best_rnn_model.pth`, and the seeded conversation shards (`TEXTS_DIR`):

```bash
pip install -r scalability_benchmarks/activation_probe/requirements.txt
PROBE_DIR=models/gavel_topicrnn TEXTS_DIR=/path/to/seeded_texts \
  python3 scalability_benchmarks/activation_probe/bench_classifier.py --n_conv 2000
```

### ModernBERT Web Detector

Requires one CUDA GPU with `flash-attn` installed, the shipped checkpoint `models/modernBERT_semantic_detector/best_model.pt`, and unpacked samples from `web_agents/datasets/semantic_canaries/`:

```bash
python3 scalability_benchmarks/modernbert_web/web_bench.py \
  --data /path/to/cc_sample_2000.jsonl \
  --pos /path/to/k7_positives_500.jsonl
```
