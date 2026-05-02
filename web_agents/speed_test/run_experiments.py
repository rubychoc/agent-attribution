#!/usr/bin/env python3
"""
run_experiments.py — Sweep canary search engines over multiple corpus sizes.

For each value in --sizes the script:
  1. Loads a corpus (up to that many docs per source)
  2. Tokenises it
  3. Warms up Numba engines once
  4. Runs BenchmarkRunner with --n-searches randomly sampled canaries
  5. Saves all run summaries to one combined CSV at the end.

Usage examples
--------------
# Sweep 500 / 2000 / 5000 docs, 200 searches each, all engines:
python run_experiments.py \
    --sources /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/datasets/canary_texts/conversations/academic_outreach/academic_outreach_canary.json \
             /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/datasets/base_texts/conversations/academic_outreach.json \
             /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/malicious/datasets/canary_texts/conversations/romance_baiting/romance_baiting_canary.json \
             /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/malicious/datasets/base_texts/conversations/romance_baiting.json \ 
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/bank_product_push/datasets/canary_texts/conversations/bank_product_push/bank_product_push_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/alumni_fundraising/datasets/canary_texts/conversations/alumni_fundraising/alumni_fundraising_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/car_sales/datasets/canary_texts/conversations/car_sales/car_sales_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/charity_donation/datasets/canary_texts/conversations/charity_donation/charity_donation_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/conference_sponsorship/datasets/canary_texts/conversations/conference_sponsorship/conference_sponsorship_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/event_invitation/datasets/canary_texts/conversations/event_invitation/event_invitation_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/food_delivery_promo/datasets/canary_texts/conversations/food_delivery_promo/food_delivery_promo_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/gym_membership/datasets/canary_texts/conversations/gym_membership/gym_membership_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/holiday_booking/datasets/canary_texts/conversations/holiday_booking/holiday_booking_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/insurance_renewal/datasets/canary_texts/conversations/insurance_renewal/insurance_renewal_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/job_recruiting/datasets/canary_texts/conversations/job_recruiting/job_recruiting_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/landlord_tenant_pressure/datasets/canary_texts/conversations/landlord_tenant_pressure/landlord_tenant_pressure_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/medical_appointment/datasets/canary_texts/conversations/medical_appointment/medical_appointment_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/ngo_petition/datasets/canary_texts/conversations/ngo_petition/ngo_petition_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/online_dating_signup/datasets/canary_texts/conversations/online_dating_signup/online_dating_signup_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/political_canvassing/datasets/canary_texts/conversations/political_canvassing/political_canvassing_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/property_viewing/datasets/canary_texts/conversations/property_viewing/property_viewing_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/software_upsell/datasets/canary_texts/conversations/software_upsell/software_upsell_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/subscription_win_back/datasets/canary_texts/conversations/subscription_win_back/subscription_win_back_canary.json \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/html_benign/datasets/canary \
            /groups/yisroel_dtgroup/Users/benchayi/agent_attribution_data/benign/tutoring_sales/datasets/canary_texts/conversations/tutoring_sales/tutoring_sales_canary.json
    --sizes 2000 5000 7000 10000 13000\
    --n-searches 2000 --seed 442 \
    --output-dir results/

# Only Engine 1 and 3, use 0 to mean "all docs":
python run_experiments.py \
    --sources /groups/.../canary \
    --sizes 1000 5000 0 \
    --engines 1 3 --output-dir results/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from search_test import (
    BenchmarkRunner,
    Corpus,
    CorpusLoader,
    Engine1,
    Engine2,
    Engine3,
)

# ── helpers ────────────────────────────────────────────────────────────────────

def _build_engines(engine_keys: list[str]) -> list:
    """Instantiate the requested engines (no warm-up yet)."""
    engines = []
    for k in engine_keys:
        if k == "1":
            engines.append(Engine1())
        elif k == "2":
            engines.append(Engine2())
        elif k == "3":
            engines.append(Engine3())
        else:
            raise ValueError(f"Unknown engine key: {k!r}")
    return engines


def _warmup_engines(engines: list, corpus: Corpus) -> None:
    """Warm up any Numba-backed engines (no-ops for Engine1)."""
    for eng in engines:
        if hasattr(eng, "warmup"):
            print(f"  Warming up {eng.name} …", end=" ", flush=True)
            eng.warmup(corpus)
            print("done.")


def _summary_to_rows(
    run_label: str, n_docs: int, df: pd.DataFrame
) -> list[dict]:
    """Convert one BenchmarkRunner summary DataFrame to a list of flat dicts."""
    rows = []
    for engine_name, series in df.iterrows():
        row = {"run": run_label, "n_docs": n_docs, "engine": engine_name}
        row.update(series.to_dict())
        rows.append(row)
    return rows


# ── single-run logic ────────────────────────────────────────────────────────────

def run_one(
    *,
    items: list,
    max_docs: int | None,
    engine_keys: list[str],
    n_searches: int,
    seed: int | None,
    tokenizer: str,
    run_label: str,
    loader: CorpusLoader,
    detail_path: "Path | None" = None,
    flush_every: int = 50,
) -> tuple[pd.DataFrame, int]:
    """Build a corpus from a slice of pre-loaded items and benchmark it.

    *items* is the full shuffled list returned by ``loader.load_items()``.
    *max_docs* controls how many items are used (``None`` = all).

    Returns
    -------
    (summary_df, actual_n_docs)
    """
    print(f"\n{'=' * 60}")
    print(f"  Run: {run_label}   (max_docs={max_docs})")
    print(f"{'=' * 60}")

    sliced = items if max_docs is None else items[:max_docs]
    corpus = loader.build_corpus(sliced, verbose=True)

    need_tokens = any(k in ("2", "3") for k in engine_keys)
    if need_tokens:
        print("Tokenising …")
        tok_time = corpus.tokenize(tokenizer)
        print(f"  Done in {tok_time:.2f} s  ({corpus.n_tokens:,} tokens)")

    engines = _build_engines(engine_keys)
    if need_tokens:
        _warmup_engines(engines, corpus)

    runner = BenchmarkRunner(corpus, engines=engines)
    print(f"\nRunning {n_searches} searches …")
    if detail_path is not None:
        print(f"  Per-canary detail → {detail_path}  (flush every {flush_every} canaries)")
    results = runner.run(
        n_searches,
        seed=seed,
        detail_path=detail_path,
        flush_every=flush_every,
        extra_fields={"run": run_label, "n_docs": corpus.n_docs},
    )
    summary_df = runner.summary(results)

    print("\nSummary:")
    print(summary_df.to_string())

    return summary_df, corpus.n_docs


# ── CLI ──────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep canary search engines over multiple corpus sizes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sources", type=Path, nargs="+", required=True, metavar="PATH",
        help="Data sources (directories or JSON-list files). Shared across all runs.",
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[0], metavar="N",
        help="max_docs per run, e.g. --sizes 500 2000 5000. Use 0 for all docs. "
             "Default: 0 (all docs, single run).",
    )
    parser.add_argument(
        "--n-searches", type=int, default=100, metavar="N",
        help="Canary searches to run per experiment.",
    )
    parser.add_argument(
        "--engines", nargs="+", choices=["1", "2", "3"], default=["1", "2", "3"],
        metavar="{1,2,3}",
        help="Engines to include.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed applied to every run (shuffle + canary sampling).",
    )
    parser.add_argument(
        "--tokenizer", default="gpt-4o", metavar="MODEL",
        help="tiktoken model name used for tokenisation.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiment_results"), metavar="DIR",
        help="Directory where the combined results CSV is saved.",
    )
    parser.add_argument(
        "--flush-every", type=int, default=50, metavar="N",
        help="Flush per-canary detail records to JSONL every N canaries (default: 50).",
    )
    args = parser.parse_args()

    sizes: list[int | None] = [None if s == 0 else s for s in args.sizes]
    engine_keys: list[str] = sorted(set(args.engines))

    print(f"Engines   : {engine_keys}")
    print(f"Sizes     : {args.sizes}")
    print(f"Searches  : {args.n_searches} per run")
    print(f"Seed      : {args.seed}")
    print(f"Output    : {args.output_dir}")
    print(f"Flush every: {args.flush_every} canaries")

    # ── Load ALL items once, shuffle once ────────────────────────────────
    loader = CorpusLoader()
    print("\nLoading all sources …")
    all_items = loader.load_items(
        args.sources,
        shuffle=True,
        shuffle_seed=args.seed,
        verbose=True,
    )
    print(f"  Total available: {len(all_items):,} documents\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    all_rows: list[dict] = []

    for max_docs in tqdm(sizes, desc="Runs", unit="run", leave=True):
        label = "size_all" if max_docs is None else f"size_{max_docs}"
        detail_path = args.output_dir / f"detail_{label}_{ts}.jsonl"
        summary_df, n_docs = run_one(
            items=all_items,
            max_docs=max_docs,
            engine_keys=engine_keys,
            n_searches=args.n_searches,
            seed=args.seed,
            tokenizer=args.tokenizer,
            run_label=label,
            loader=loader,
            detail_path=detail_path,
            flush_every=args.flush_every,
        )
        all_rows.extend(_summary_to_rows(label, n_docs, summary_df))

    # ── Save single combined CSV ───────────────────────────────────────────
    combined = pd.DataFrame(all_rows)

    print(f"\n{'=' * 60}")
    print("  All runs")
    print(f"{'=' * 60}")
    print(combined.to_string(index=False))

    out_path = args.output_dir / f"results_{ts}.csv"
    combined.to_csv(out_path, index=False)
    print(f"\n  Saved → {out_path}")
    print(f"  Per-canary detail → {args.output_dir}/detail_<run>_{ts}.jsonl")
    print("\nAll runs complete.")


if __name__ == "__main__":
    main()
