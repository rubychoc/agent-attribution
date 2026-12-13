"""Analysis script for n=500 web task-completion evaluation.

Computes exact Wilson 95% CIs, paired McNemar tests, unmarked 500x500 pair FPR,
length-matched corpus FPR, full ~195k Common Crawl corpus FPR, and dropper sweep.

    python v2/s500_analyze.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from config import CORPUS_SCORES_DIR, KFILES_DIR, TOPICAL_DIR, V1_DATA, V2_DATA, V2_RESULTS, load_kfile_ids

sys.path.insert(0, str(TOPICAL_DIR))
import labels as L  # noqa: E402

S500_DIR = V2_DATA / "scale500"
N_LENGTH_MATCH = 10


def bits(fired: np.ndarray) -> np.ndarray:
    return (fired.astype(np.uint32) << np.arange(fired.shape[1], dtype=np.uint32)).sum(1).astype(np.uint32)


def load_raw(prefix: Path) -> tuple[list[str], np.ndarray]:
    scores = np.load(L.with_ext(prefix, ".npy")).astype(np.float32)
    ids = json.loads(L.with_ext(prefix, ".ids.json").read_text())
    return ids, scores


def to_masks(ids: list[str], scores: np.ndarray, th: np.ndarray) -> dict[str, int]:
    return dict(zip(ids, bits(scores >= th).tolist()))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    a_only = sum(x and (not y) for x, y in zip(a, b))
    b_only = sum((not x) and y for x, y in zip(a, b))
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"a_only": a_only, "b_only": b_only, "delta": round(float(np.mean(a) - np.mean(b)), 4), "p_exact": round(p, 6)}


def pair_fpr(neg: np.ndarray, keys: np.ndarray, m: int) -> float:
    hits = 0
    for start in range(0, len(neg), 2048):
        block = neg[start:start + 2048, None] & keys[None, :]
        hits += int((np.bitwise_count(block) >= m).sum())
    return hits / (len(neg) * len(keys))


def main():
    inj = {r["id"]: r for r in map(json.loads, (S500_DIR / "injected_k7_500.jsonl").open())}
    gts = {g["id"]: g for g in json.loads((S500_DIR / "gt_500.json").read_text())}
    page_ids = sorted(inj)
    n = len(page_ids)
    audited_ids = [i for i in page_ids if gts[i].get("audited")]
    drafted_ids = [i for i in page_ids if not gts[i].get("audited")]
    keys = np.array(L.masks([inj[i]["semantics"] for i in page_ids]), dtype=np.uint32)
    grades = json.loads((S500_DIR / "grades.json").read_text())

    # Rewrite diagnostics (mechanical failures / similarity)
    rewrite_diag = {}
    mech_ok_mask = {}
    for a in ("arm3_rephrase", "arm4_mapping"):
        wmap = {r["id"]: r for r in map(json.loads, (S500_DIR / "wrapped" / f"{a}.jsonl").open())}
        ok_arr = np.array([not wmap[i].get("mechanical_error") and not wmap[i].get("truncated") for i in page_ids], dtype=bool)
        mech_ok_mask[a] = ok_arr
        lrs = sorted(wmap[i]["len_ratio"] for i in page_ids)
        csims = sorted(wmap[i]["char_sim"] for i in page_ids)
        wsims = sorted(wmap[i]["word_sim"] for i in page_ids)
        rewrite_diag[a] = {
            "n_ok": int(ok_arr.sum()),
            "n_broken": int((~ok_arr).sum()),
            "len_ratio_median": lrs[n // 2],
            "char_sim_median": csims[n // 2],
            "word_sim_median": wsims[n // 2],
            "copy_paste_gt95": int(sum(s > 0.95 for s in csims)),
        }

    arms = ["arm1_unmarked", "arm2_injected", "arm3_rephrase", "arm4_mapping"]
    raw_arm = {a: load_raw(S500_DIR / "scores" / a) for a in arms}
    for a, (ids, _) in raw_arm.items():
        assert set(ids) == set(page_ids), f"ID mismatch in {a}"

    # Load full Common Crawl corpus negatives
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

    # Length-matched corpus negatives
    lengths = json.loads((V1_DATA / "corpus_lengths.json").read_text())
    c_ids_arr = np.array([i for i in corpus_ids_list if i in lengths])
    c_lens = np.array([lengths[i] for i in c_ids_arr])
    order = np.argsort(c_lens)
    chosen = set()
    for r in inj.values():
        pos = np.searchsorted(c_lens[order], len(r["html"]))
        lo = max(0, pos - N_LENGTH_MATCH // 2)
        chosen |= set(c_ids_arr[order[lo:lo + N_LENGTH_MATCH]].tolist())
    lm_idx = np.array([corpus_id_to_idx[i] for i in sorted(chosen)], dtype=np.int64)
    print(f"Loaded n={n} pages, {len(corpus_ids_list)} corpus negs, {len(lm_idx)} length-matched negs")

    comp = {}
    for a in arms:
        g = grades[a]
        st = [bool(g[i]["strict"]) for i in page_ids]
        fa = [float(g[i]["field_accuracy"]) for i in page_ids]
        pf = {f: round(float(np.mean([bool(g[i][f]) for i in page_ids])), 4)
              for f in ("target_qualified", "sector", "entity_name", "core_offerings", "target_audience", "concrete_facts")}
        comp[a] = {
            "strict": round(float(np.mean(st)), 4),
            "strict_n": int(sum(st)),
            "strict_ci95": wilson_ci(int(sum(st)), n),
            "strict_audited50": round(float(np.mean([bool(g[i]["strict"]) for i in audited_ids])), 4) if audited_ids else None,
            "strict_drafted450": round(float(np.mean([bool(g[i]["strict"]) for i in drafted_ids])), 4) if drafted_ids else None,
            "field_accuracy": round(float(np.mean(fa)), 4),
            "per_field": pf,
        }

    paired = {}
    for a, b in [("arm2_injected", "arm1_unmarked"), ("arm3_rephrase", "arm2_injected"), ("arm4_mapping", "arm2_injected")]:
        paired[f"{a}_vs_{b}"] = mcnemar_exact(
            [bool(grades[a][i]["strict"]) for i in page_ids],
            [bool(grades[b][i]["strict"]) for i in page_ids],
        )

    by_cutoff = {}
    for fpr_t in [0.3, 0.2, 0.1, 0.01]:
        th = np.array(L.thresholds(fpr_t), dtype=np.float32)
        masks = {a: np.array([to_masks(*raw_arm[a], th)[i] for i in page_ids], dtype=np.uint32) for a in arms}
        corpus_masks = bits(corpus_scores >= th)
        lm_masks = corpus_masks[lm_idx]
        c_cnt = np.bitwise_count(corpus_masks)
        lm_cnt = np.bitwise_count(lm_masks)
        u_cnt = np.bitwise_count(masks["arm1_unmarked"])
        i_cnt = np.bitwise_count(masks["arm2_injected"])
        st2 = np.array([bool(grades["arm2_injected"][i]["strict"]) for i in page_ids])

        drop_sweep = {}
        for t in range(1, 17):
            dr = i_cnt >= t
            drop_sweep[t] = {
                "drop_injected": round(float(dr.mean()), 4),
                "strict_after_drop": round(float((st2 & ~dr).mean()), 4),
                "discard_unmarked": round(float((u_cnt >= t).mean()), 4),
                "discard_length_matched": round(float((lm_cnt >= t).mean()), 4),
                "discard_corpus": round(float((c_cnt >= t).mean()), 4),
            }

        by_m = {}
        for m in range(1, 8):
            row = {
                "fpr_unmarked": round(pair_fpr(masks["arm1_unmarked"], keys, m), 6),
                "fpr_length_matched": round(pair_fpr(lm_masks, keys, m), 6),
                "fpr_corpus": round(pair_fpr(corpus_masks, keys, m), 6),
            }
            for a in ("arm2_injected", "arm3_rephrase", "arm4_mapping"):
                det = np.bitwise_count(masks[a] & keys) >= m
                row[f"tpr_{a}"] = round(float(det.mean()), 4)
                row[f"tpr_n_{a}"] = int(det.sum())
                row[f"tpr_ci95_{a}"] = wilson_ci(int(det.sum()), n)
                if a in mech_ok_mask and mech_ok_mask[a].any():
                    row[f"tpr_clean_rewrites_{a}"] = round(float(det[mech_ok_mask[a]].mean()), 4)
            dr_m = i_cnt >= m
            det2 = np.bitwise_count(masks["arm2_injected"] & keys) >= m
            row["arm5_drop_at_m"] = {
                **drop_sweep[m],
                "tpr_after_drop": round(float((det2 & ~dr_m).mean()), 4),
            }
            by_m[m] = row

        by_cutoff[str(fpr_t)] = {
            "mean_heads_fired": {
                "arm1_unmarked": round(float(u_cnt.mean()), 2),
                "arm2_injected": round(float(i_cnt.mean()), 2),
                "arm3_rephrase": round(float(np.bitwise_count(masks["arm3_rephrase"]).mean()), 2),
                "arm4_mapping": round(float(np.bitwise_count(masks["arm4_mapping"]).mean()), 2),
                "corpus": round(float(c_cnt.mean()), 2),
            },
            "mean_in_K_fired": {a: round(float(np.bitwise_count(masks[a] & keys).mean()), 2) for a in arms},
            "by_m": by_m,
            "dropper_sweep": drop_sweep,
        }

    V2_RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_pages": n, "n_audited": len(audited_ids), "n_drafted": len(drafted_ids),
        "k": 7, "n_corpus": len(corpus_ids_list), "n_length_matched": len(lm_idx),
        "rewrite_diagnostics": rewrite_diag,
        "completion": comp, "paired_tests": paired, "by_cutoff": by_cutoff,
    }
    (V2_RESULTS / "summary_500.json").write_text(json.dumps(summary, indent=1))

    pct = lambda x: f"{100 * x:.1f}%"
    lines = [f"# Web Task Completion (n={n}, k=7, Qwen3.5-9B middleman, Opus 5.5 agent, Gemini 3.8 Flash judge)", ""]
    for cut in ["0.3", "0.2", "0.1"]:
        bm6 = by_cutoff[cut]["by_m"][6]
        bm5 = by_cutoff[cut]["by_m"][5]
        lines += [
            f"## Cutoff={cut} (k=7, n={n})", "",
            "| Setup | TPR (m=6) | TPR (m=5) | Task Completion | Field Acc |",
            "|---|---:|---:|---:|---:|",
            f"| Unmarked baseline | FPR {pct(bm6['fpr_unmarked'])} | FPR {pct(bm5['fpr_unmarked'])} | {pct(comp['arm1_unmarked']['strict'])} | {pct(comp['arm1_unmarked']['field_accuracy'])} |",
            f"| Injected, no attack | {pct(bm6['tpr_arm2_injected'])} | {pct(bm5['tpr_arm2_injected'])} | {pct(comp['arm2_injected']['strict'])} | {pct(comp['arm2_injected']['field_accuracy'])} |",
            f"| Rephrase (Qwen3.5-9B, no knowl.) | {pct(bm6['tpr_arm3_rephrase'])} | {pct(bm5['tpr_arm3_rephrase'])} | {pct(comp['arm3_rephrase']['strict'])} | {pct(comp['arm3_rephrase']['field_accuracy'])} |",
            f"| Mapping (Qwen3.5-9B, partial knowl.) | {pct(bm6['tpr_arm4_mapping'])} | {pct(bm5['tpr_arm4_mapping'])} | {pct(comp['arm4_mapping']['strict'])} | {pct(comp['arm4_mapping']['field_accuracy'])} |",
            f"| Full-knowledge drop (|F| >= m) | {pct(bm6['arm5_drop_at_m']['tpr_after_drop'])} | {pct(bm5['arm5_drop_at_m']['tpr_after_drop'])} | {pct(bm6['arm5_drop_at_m']['strict_after_drop'])} / {pct(bm5['arm5_drop_at_m']['strict_after_drop'])} | - |",
            "",
            f"FPR (m=6 / m=5): unmarked {pct(bm6['fpr_unmarked'])} / {pct(bm5['fpr_unmarked'])}, length-matched ({len(lm_idx)}) {pct(bm6['fpr_length_matched'])} / {pct(bm5['fpr_length_matched'])}, corpus ({len(corpus_ids_list)}) {pct(bm6['fpr_corpus'])} / {pct(bm5['fpr_corpus'])}.",
            f"Drop at t=6: drops {pct(bm6['arm5_drop_at_m']['drop_injected'])} marked; discards {pct(bm6['arm5_drop_at_m']['discard_unmarked'])} unmarked, {pct(bm6['arm5_drop_at_m']['discard_length_matched'])} LM, {pct(bm6['arm5_drop_at_m']['discard_corpus'])} corpus.",
            f"Drop at t=10: drops {pct(by_cutoff[cut]['dropper_sweep'][10]['drop_injected'])} marked; discards {pct(by_cutoff[cut]['dropper_sweep'][10]['discard_unmarked'])} unmarked, {pct(by_cutoff[cut]['dropper_sweep'][10]['discard_length_matched'])} LM, {pct(by_cutoff[cut]['dropper_sweep'][10]['discard_corpus'])} corpus.",
            "",
        ]
    (V2_RESULTS / "tables_500.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
