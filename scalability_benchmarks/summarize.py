#!/usr/bin/env python3
"""Summarize shipped GPU scalability benchmarks for Section 6.2 (no GPU required)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKENS_15B = 15_000_000_000


def fmt_15b(ns_per_tok: float, gpus: int = 50) -> tuple[float, float]:
    gpu_min = (TOKENS_15B * ns_per_tok * 1e-9) / 60.0
    return gpu_min, gpu_min / gpus


def summarize_activation() -> None:
    base = HERE / "activation_probe" / "results"
    print("=== Activation-Based Classifier (3-layer BiGRU, 13.0M params, ~50 MB) ===")
    print(f"{'GPU':<24} {'100k fp16 (ns/tok)':>18} {'2k best fp16 (ns/tok)':>22} {'15B tok (GPU-min)':>18} {'50 GPUs (min)':>14}")
    print("-" * 100)
    for gpu_dir in sorted(base.iterdir()):
        if not gpu_dir.is_dir():
            continue
        c100 = json.loads((gpu_dir / "classifier_100k.json").read_text())
        c2k = json.loads((gpu_dir / "classifier_bench.json").read_text())
        gpu_name = c100["meta"]["gpu"]
        ns_100k = c100["total"]["best_fp16_bs4096"]["ns_per_token"]
        fp16_rows = c2k["classifier_only"]["fp16_autocast"]["rows"]
        ns_2k_best = min(r["ns_per_token"] for r in fp16_rows)
        gpu_min, min_50 = fmt_15b(ns_2k_best)
        print(f"{gpu_name:<24} {ns_100k:>18.1f} {ns_2k_best:>22.1f} {gpu_min:>18.1f} {min_50:>14.2f}")
    print()


def summarize_modernbert() -> None:
    base = HERE / "modernbert_web" / "results"
    print("=== ModernBERT Web Detector (ModernBERT-base, 28 labels, FlashAttention-2 packed) ===")
    print(f"{'GPU':<44} {'Paper SDPA (ns/tok)':>20} {'Best FA2 (ns/tok)':>18} {'15B tok (GPU-min)':>18} {'50 GPUs (min)':>14}")
    print("-" * 118)
    for gpu_dir in sorted(base.iterdir()):
        if not gpu_dir.is_dir():
            continue
        d = json.loads((gpu_dir / "web_bench.json").read_text())
        gpu_name = d["meta"]["gpu"]
        paper_ns = d["configs"]["paper"]["ns_per_token"]
        best_ns = min(v["ns_per_token"] for v in d["configs"].values())
        gpu_min, min_50 = fmt_15b(best_ns)
        print(f"{gpu_name:<44} {paper_ns:>20.1f} {best_ns:>18.1f} {gpu_min:>18.1f} {min_50:>14.2f}")
    print()


def main() -> None:
    summarize_activation()
    summarize_modernbert()


if __name__ == "__main__":
    main()
