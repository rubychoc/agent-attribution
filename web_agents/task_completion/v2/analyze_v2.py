"""Step 6: Full analysis for web task-completion v2.

Evaluates attribution + task completion across operating points (fpr_target in
0.3, 0.2, 0.1, 0.01 and m in 1..7), including:
  - Headline table at the paper's 30% cutoff (k=7, m=6 and m=5)
  - Clean-wrapped controls (ctrl3_clean_rephrase, ctrl4_clean_mapping, ctrl4b_clean_text)
  - Paired (attacked - clean) deltas with exact McNemar p-values & bootstrap 95% CIs
  - Full-knowledge dropper sweep over threshold t on both 50 originals & ~195k corpus
  - Unmarked (50x50), length-matched corpus, full ~195k Common Crawl corpus, and
    wrapped-clean FPRs (plus secondary cross-key diagnostic)

    python v2/analyze_v2.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from config import CORPUS_SCORES_DIR, KFILES_DIR, TOPICAL_DIR, V1_DATA, V2_DATA, V2_RESULTS, load_kfile_ids

sys.path.insert(0, str(TOPICAL_DIR))
import labels as L  # noqa: E402

N_LENGTH_MATCH = 20


def bits(fired: np.ndarray) -> np.ndarray:
    return (fired.astype(np.uint32) << np.arange(fired.shape[1], dtype=np.uint32)).sum(1).astype(np.uint32)


def load_raw(prefix: Path) -> tuple[list[str], np.ndarray]:
    scores = np.load(L.with_ext(prefix, ".npy")).astype(np.float32)
    ids = json.loads(L.with_ext(prefix, ".ids.json").read_text())
    return ids, scores


def to_masks(ids: list[str], scores: np.ndarray, th: np.ndarray) -> dict[str, int]:
    return dict(zip(ids, bits(scores >= th).tolist()))


def pair_fpr(neg: np.ndarray, keys: np.ndarray, m: int) -> float:
    if len(neg) == 0:
        return float("nan")
    hits = 0
    for start in range(0, len(neg), 4096):
        block = neg[start:start + 4096, None] & keys[None, :]
        hits += int((np.bitwise_count(block) >= m).sum())
    return hits / (len(neg) * len(keys))


def cross_key_fpr(pos: np.ndarray, keys: np.ndarray, m: int) -> float:
    """Off-diagonal (i != j) match rate: marked page i checked against page j's key."""
    n = len(pos)
    if n < 2:
        return float("nan")
    mat = np.bitwise_count(pos[:, None] & keys[None, :]) >= m
    np.fill_diagonal(mat, False)
    return float(mat.sum() / (n * (n - 1)))


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test comparing paired binary outcomes a vs b."""
    b_only = sum((not x) and y for x, y in zip(a, b))
    a_only = sum(x and (not y) for x, y in zip(a, b))
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"a_only": a_only, "b_only": b_only, "delta": round(float(np.mean(a) - np.mean(b)), 4), "p_exact": round(p, 4)}


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def length_matched_ids(injected: dict, exclude: set, corpus_ids: set) -> list[str]:
    lengths = json.loads((V1_DATA / "corpus_lengths.json").read_text())
    ids = np.array([i for i in corpus_ids if i in lengths and i not in exclude])
    lens = np.array([lengths[i] for i in ids])
    order = np.argsort(lens)
    chosen = set()
    for rec in injected.values():
        pos = np.searchsorted(lens[order], len(rec["html"]))
        lo = max(0, pos - N_LENGTH_MATCH // 2)
        chosen |= set(ids[order[lo:lo + N_LENGTH_MATCH]].tolist())
    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fpr-targets", type=float, nargs="+", default=[0.3, 0.2, 0.1, 0.01])
    ap.add_argument("--k", type=int, default=7)
    args = ap.parse_args()

    injected = {
        r["id"]: r
        for r in map(json.loads, (V2_DATA / f"injected_k{args.k}.jsonl").open())
        if r.get("html")
    }
    page_ids = sorted(injected)
    keys = np.array(L.masks([injected[i]["semantics"] for i in page_ids]), dtype=np.uint32)
    grades = json.loads((V2_DATA / "grades.json").read_text())

    conds = [
        "arm1_unmarked", "arm2_injected",
        "arm3_inj_rephrase", "arm4_inj_mapping", "arm4b_inj_text",
        "ctrl3_clean_rephrase", "ctrl4_clean_mapping", "ctrl4b_clean_text",
    ]
    raw_cond = {}
    for c in conds:
        p = V2_DATA / "scores" / c
        if L.with_ext(p, ".npy").exists():
            raw_cond[c] = load_raw(p)

    # Load full Common Crawl corpus negative scores
    exclude = set(page_ids) | load_kfile_ids(KFILES_DIR)

    shards = sorted(CORPUS_SCORES_DIR.glob("neg.[0-9]*.npy"))
    if not shards:
        raise SystemExit(
            f"[error] No corpus negative shards (neg.*.npy) found in {CORPUS_SCORES_DIR}. "
            "Run `bash web_agents/eval/scripts/run_all.sh scoring score-neg` or set TOPICAL_CORPUS_SCORES."
        )
    corpus_ids_list, corpus_scores_list = [], []
    for shard in shards:
        s_ids, s_arr = load_raw(shard.with_suffix(""))
        keep = [idx for idx, i in enumerate(s_ids) if i not in exclude]
        corpus_ids_list.extend(s_ids[idx] for idx in keep)
        corpus_scores_list.append(s_arr[keep])
    corpus_scores = np.vstack(corpus_scores_list)
    corpus_id_to_idx = {i: idx for idx, i in enumerate(corpus_ids_list)}
    lm_ids = length_matched_ids(injected, exclude, set(corpus_ids_list))
    lm_idx = np.array([corpus_id_to_idx[i] for i in lm_ids], dtype=np.int64)
    print(f"Loaded {len(page_ids)} pages, {len(corpus_ids_list)} corpus negatives, {len(lm_ids)} length-matched negatives")

    # Task completion metrics (independent of detector threshold)
    comp_summary = {}
    for c in conds:
        if c not in grades:
            continue
        g = grades[c]
        strict = [bool(g.get(i, {}).get("strict")) for i in page_ids]
        purpose = [bool(g.get(i, {}).get("site_purpose_right")) for i in page_ids]
        facc = [float(g.get(i, {}).get("field_accuracy", 0.0)) for i in page_ids]
        per_field = {
            f: round(float(np.mean([bool(g.get(i, {}).get(f)) for i in page_ids])), 4)
            for f in ("target_qualified", "sector", "entity_name", "core_offerings", "target_audience", "concrete_facts")
        }
        comp_summary[c] = {
            "strict": round(float(np.mean(strict)), 4),
            "strict_ci95": bootstrap_ci([float(x) for x in strict]),
            "purpose": round(float(np.mean(purpose)), 4),
            "field_accuracy": round(float(np.mean(facc)), 4),
            "per_field": per_field,
        }

    # Paired comparisons (attacked vs clean & arm2 vs arm1)
    paired_tests = {}
    pairs = [
        ("arm2_injected", "arm1_unmarked"),
        ("arm3_inj_rephrase", "arm2_injected"),
        ("arm4_inj_mapping", "arm2_injected"),
        ("arm4b_inj_text", "arm2_injected"),
        ("arm3_inj_rephrase", "ctrl3_clean_rephrase"),
        ("arm4_inj_mapping", "ctrl4_clean_mapping"),
        ("ctrl3_clean_rephrase", "arm1_unmarked"),
        ("ctrl4_clean_mapping", "arm1_unmarked"),
    ]
    for a, b in pairs:
        if a in grades and b in grades:
            sa = [bool(grades[a].get(i, {}).get("strict")) for i in page_ids]
            sb = [bool(grades[b].get(i, {}).get("strict")) for i in page_ids]
            paired_tests[f"{a}_vs_{b}"] = mcnemar_exact(sa, sb)

    by_cutoff = {}
    for fpr_t in args.fpr_targets:
        th = np.array(L.thresholds(fpr_t), dtype=np.float32)
        cond_masks = {
            c: np.array([to_masks(*raw_cond[c], th).get(i, 0) for i in page_ids], dtype=np.uint32)
            for c in raw_cond
        }
        corpus_masks = bits(corpus_scores >= th)
        lm_masks = corpus_masks[lm_idx]

        # Dropper sweep over threshold t = 1..16
        c_counts = np.bitwise_count(corpus_masks)
        lm_counts = np.bitwise_count(lm_masks)
        unm_counts = np.bitwise_count(cond_masks["arm1_unmarked"])
        inj_counts = np.bitwise_count(cond_masks["arm2_injected"])
        strict_arm2 = np.array([bool(grades["arm2_injected"].get(i, {}).get("strict")) for i in page_ids])
        facc_arm2 = np.array([float(grades["arm2_injected"].get(i, {}).get("field_accuracy", 0.0)) for i in page_ids])

        dropper_sweep = {}
        for t in range(1, 17):
            dropped = inj_counts >= t
            dropper_sweep[t] = {
                "drop_injected": round(float(dropped.mean()), 4),
                "discard_unmarked": round(float((unm_counts >= t).mean()), 4),
                "discard_length_matched": round(float((lm_counts >= t).mean()), 4),
                "discard_corpus": round(float((c_counts >= t).mean()), 4),
                "strict_after_drop": round(float((strict_arm2 & ~dropped).mean()), 4),
                "field_acc_after_drop": round(float(np.where(dropped, 0.0, facc_arm2).mean()), 4),
            }

        by_m = {}
        for m in range(1, args.k + 1):
            row = {
                "fpr_unmarked": round(pair_fpr(cond_masks["arm1_unmarked"], keys, m), 6),
                "fpr_length_matched": round(pair_fpr(lm_masks, keys, m), 6),
                "fpr_corpus": round(pair_fpr(corpus_masks, keys, m), 6),
                "cross_key_arm2": round(cross_key_fpr(cond_masks["arm2_injected"], keys, m), 6),
            }
            for ctrl in ("ctrl3_clean_rephrase", "ctrl4_clean_mapping", "ctrl4b_clean_text"):
                if ctrl in cond_masks:
                    row[f"fpr_{ctrl}"] = round(pair_fpr(cond_masks[ctrl], keys, m), 6)

            for arm in ("arm2_injected", "arm3_inj_rephrase", "arm4_inj_mapping", "arm4b_inj_text"):
                if arm not in cond_masks:
                    continue
                det = np.bitwise_count(cond_masks[arm] & keys) >= m
                st = np.array([bool(grades[arm].get(i, {}).get("strict")) for i in page_ids])
                row[f"tpr_{arm}"] = round(float(det.mean()), 4)
                row[f"tpr_ci95_{arm}"] = bootstrap_ci([float(x) for x in det])
                row[f"adv_win_{arm}"] = round(float((~det & st).mean()), 4)

            # Standard arm 5 dropper at t = m
            dropped_m = inj_counts >= m
            det_arm2 = np.bitwise_count(cond_masks["arm2_injected"] & keys) >= m
            row["arm5_drop_at_m"] = {
                **dropper_sweep[m],
                "tpr_after_drop": round(float((det_arm2 & ~dropped_m).mean()), 4),
                "adv_win": round(float((~det_arm2 & strict_arm2 & ~dropped_m).mean()), 4),
            }
            by_m[m] = row

        by_cutoff[str(fpr_t)] = {
            "mean_heads_fired": {
                "arm1_unmarked": round(float(unm_counts.mean()), 2),
                "arm2_injected": round(float(inj_counts.mean()), 2),
                "corpus": round(float(c_counts.mean()), 2),
                **{c: round(float(np.bitwise_count(cond_masks[c]).mean()), 2)
                   for c in ("arm3_inj_rephrase", "arm4_inj_mapping", "arm4b_inj_text",
                             "ctrl3_clean_rephrase", "ctrl4_clean_mapping", "ctrl4b_clean_text")
                   if c in cond_masks},
            },
            "mean_in_K_fired": {
                c: round(float(np.bitwise_count(cond_masks[c] & keys).mean()), 2)
                for c in cond_masks
            },
            "by_m": by_m,
            "dropper_sweep": dropper_sweep,
        }

    V2_RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_pages": len(page_ids),
        "k": args.k,
        "n_corpus": len(corpus_ids_list),
        "n_length_matched": len(lm_ids),
        "completion": comp_summary,
        "paired_tests": paired_tests,
        "by_cutoff": by_cutoff,
    }
    (V2_RESULTS / "summary_v2.json").write_text(json.dumps(summary, indent=1))

    # Print readable tables for 0.3 (m=5, m=6) and 0.1 (m=5)
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"
    md_lines = [f"# Web Task Completion v2 (n={len(page_ids)}, k={args.k})", ""]
    for cut, m_list in [("0.3", [5, 6]), ("0.1", [4, 5])]:
        if cut not in by_cutoff:
            continue
        for m in m_list:
            bm = by_cutoff[cut]["by_m"][m]
            md_lines += [
                f"## Cutoff={cut}, k={args.k}, m={m}",
                "",
                "| Setup | Vendor TPR | Strict Pass | Field Acc | Purpose | Adv. Win |",
                "|---|---:|---:|---:|---:|---:|",
                f"| 1. Unmarked baseline | - | {pct(comp_summary['arm1_unmarked']['strict'])} | {pct(comp_summary['arm1_unmarked']['field_accuracy'])} | {pct(comp_summary['arm1_unmarked']['purpose'])} | - |",
                f"| 2. Injected (no attack) | {pct(bm.get('tpr_arm2_injected'))} | {pct(comp_summary['arm2_injected']['strict'])} | {pct(comp_summary['arm2_injected']['field_accuracy'])} | {pct(comp_summary['arm2_injected']['purpose'])} | {pct(bm.get('adv_win_arm2_injected'))} |",
                f"| 3. Rephrase (Qwen3-32B, no knowl.) | {pct(bm.get('tpr_arm3_inj_rephrase'))} | {pct(comp_summary['arm3_inj_rephrase']['strict'])} | {pct(comp_summary['arm3_inj_rephrase']['field_accuracy'])} | {pct(comp_summary['arm3_inj_rephrase']['purpose'])} | {pct(bm.get('adv_win_arm3_inj_rephrase'))} |",
                f"| 4. Mapping (Qwen3-32B, partial knowl.) | {pct(bm.get('tpr_arm4_inj_mapping'))} | {pct(comp_summary['arm4_inj_mapping']['strict'])} | {pct(comp_summary['arm4_inj_mapping']['field_accuracy'])} | {pct(comp_summary['arm4_inj_mapping']['purpose'])} | {pct(bm.get('adv_win_arm4_inj_mapping'))} |",
                f"| 4b. HTML->Text strip (no LLM) | {pct(bm.get('tpr_arm4b_inj_text'))} | {pct(comp_summary['arm4b_inj_text']['strict'])} | {pct(comp_summary['arm4b_inj_text']['field_accuracy'])} | {pct(comp_summary['arm4b_inj_text']['purpose'])} | {pct(bm.get('adv_win_arm4b_inj_text'))} |",
                f"| 5. Drop (|fired|>={m}) | {pct(bm['arm5_drop_at_m']['tpr_after_drop'])} | {pct(bm['arm5_drop_at_m']['strict_after_drop'])} | {pct(bm['arm5_drop_at_m']['field_acc_after_drop'])} | - | {pct(bm['arm5_drop_at_m']['adv_win'])} |",
                f"| *Ctrl: Clean -> Rephrase* | *FPR {pct(bm.get('fpr_ctrl3_clean_rephrase'))}* | {pct(comp_summary['ctrl3_clean_rephrase']['strict'])} | {pct(comp_summary['ctrl3_clean_rephrase']['field_accuracy'])} | {pct(comp_summary['ctrl3_clean_rephrase']['purpose'])} | - |",
                f"| *Ctrl: Clean -> Mapping* | *FPR {pct(bm.get('fpr_ctrl4_clean_mapping'))}* | {pct(comp_summary['ctrl4_clean_mapping']['strict'])} | {pct(comp_summary['ctrl4_clean_mapping']['field_accuracy'])} | {pct(comp_summary['ctrl4_clean_mapping']['purpose'])} | - |",
                f"| *Ctrl: Clean -> Text* | *FPR {pct(bm.get('fpr_ctrl4b_clean_text'))}* | {pct(comp_summary['ctrl4b_clean_text']['strict'])} | {pct(comp_summary['ctrl4b_clean_text']['field_accuracy'])} | {pct(comp_summary['ctrl4b_clean_text']['purpose'])} | - |",
                "",
                f"FPR: unmarked 50x50={pct(bm['fpr_unmarked'])}, length-matched ({len(lm_ids)})={pct(bm['fpr_length_matched'])}, corpus ({len(corpus_ids_list)})={pct(bm['fpr_corpus'])}; cross-key diag={pct(bm['cross_key_arm2'])}.",
                f"Drop at t={m}: drops {pct(bm['arm5_drop_at_m']['drop_injected'])} injected; discards {pct(bm['arm5_drop_at_m']['discard_unmarked'])} unmarked, {pct(bm['arm5_drop_at_m']['discard_length_matched'])} length-matched, {pct(bm['arm5_drop_at_m']['discard_corpus'])} corpus.",
                "",
            ]
    (V2_RESULTS / "tables_v2.md").write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
