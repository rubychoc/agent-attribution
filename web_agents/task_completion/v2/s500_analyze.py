"""Analysis script for n=500 web task-completion evaluation.

Computes exact Wilson 95% CIs, paired McNemar tests, unmarked 500x500 pair FPR,
length-matched corpus FPR, full ~195k Common Crawl corpus FPR, dropper sweep,
and the 7/7 detector-verified marked subset (n=129 at cutoff=0.3, Table 2 of
the main paper).

    python v2/s500_analyze.py                      # full run with neg.*.npy shards
    python v2/s500_analyze.py --from-saved-corpus  # CPU-only Tier (a) using saved corpus FPR
"""
import argparse
import gzip
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

V2_DIR = Path(__file__).resolve().parent
TASK_DIR = V2_DIR.parent
V1_DATA = TASK_DIR / "data"
V2_DATA = V1_DATA / "v2"
V2_RESULTS = TASK_DIR / "results" / "v2"
_SEMANTIC_DIR = TASK_DIR.parent / "semantic_canaries"
TOPICAL_DIR = _SEMANTIC_DIR if _SEMANTIC_DIR.exists() else TASK_DIR.parent / "topical_canaries"
CORPUS_SCORES_DIR = Path(os.environ.get("TOPICAL_CORPUS_SCORES", TOPICAL_DIR / "scores"))
KFILES_DIR = Path(os.environ.get("TOPICAL_KFILES", TASK_DIR.parent / "datasets" / "semantic_canaries" / "k_semantics"))


def load_kfile_ids(kfiles_dir: Path) -> set[str]:
    ids: set[str] = set()
    for k in (3, 5, 7, 9, 11):
        for name in (f"{k}_semantics.json.gz", f"{k}_semantics.json"):
            p = kfiles_dir / name
            if p.exists():
                opener = gzip.open if p.suffix == ".gz" else open
                with opener(p, "rt", encoding="utf-8") as f:
                    ids.update(r["id"] for r in json.load(f))
                break
    return ids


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--from-saved-corpus",
        action="store_true",
        help="Recompute all n=500 and verified n=129 metrics from shipped scores/grades while reusing 194k corpus FPRs from results/v2/summary_500.json.",
    )
    args = ap.parse_args()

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

    # Load full Common Crawl corpus negatives (or reuse saved corpus metrics in CPU-only Tier (a) mode)
    saved_summary = None
    corpus_scores = None
    lm_idx = np.array([], dtype=np.int64)
    n_corpus = 0
    n_length_matched = 0

    if args.from_saved_corpus:
        saved_path = V2_RESULTS / "summary_500.json"
        if not saved_path.exists():
            raise SystemExit(f"[error] --from-saved-corpus requires {saved_path}")
        saved_summary = json.loads(saved_path.read_text())
        n_corpus = int(saved_summary["n_corpus"])
        n_length_matched = int(saved_summary["n_length_matched"])
        print(f"Loaded n={n} pages (reusing saved corpus metrics: {n_corpus} corpus negs, {n_length_matched} length-matched)")
    else:
        exclude = set(page_ids) | load_kfile_ids(KFILES_DIR)

        shards = sorted(CORPUS_SCORES_DIR.glob("neg.[0-9]*.npy"))
        if not shards:
            raise SystemExit(
                f"[error] No corpus negative shards (neg.*.npy) found in {CORPUS_SCORES_DIR}. "
                "Run `bash web_agents/eval/scripts/run_all.sh scoring score-neg`, set TOPICAL_CORPUS_SCORES, "
                "or pass --from-saved-corpus for CPU-only verification of shipped scores."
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
        n_corpus = len(corpus_ids_list)
        n_length_matched = len(lm_idx)
        print(f"Loaded n={n} pages, {n_corpus} corpus negs, {n_length_matched} length-matched negs")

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

    st_by_arm = {a: np.array([bool(grades[a][i]["strict"]) for i in page_ids]) for a in arms}
    fa_by_arm = {a: np.array([float(grades[a][i]["field_accuracy"]) for i in page_ids]) for a in arms}

    by_cutoff = {}
    for fpr_t in [0.3, 0.2, 0.1, 0.01]:
        th = np.array(L.thresholds(fpr_t), dtype=np.float32)
        masks = {a: np.array([to_masks(*raw_arm[a], th)[i] for i in page_ids], dtype=np.uint32) for a in arms}
        u_cnt = np.bitwise_count(masks["arm1_unmarked"])
        i_cnt = np.bitwise_count(masks["arm2_injected"])
        st1 = st_by_arm["arm1_unmarked"]
        st2 = st_by_arm["arm2_injected"]

        saved_cut = saved_summary["by_cutoff"][str(fpr_t)] if saved_summary is not None else None
        if corpus_scores is not None:
            corpus_masks = bits(corpus_scores >= th)
            lm_masks = corpus_masks[lm_idx]
            c_cnt = np.bitwise_count(corpus_masks)
            lm_cnt = np.bitwise_count(lm_masks)
            mean_corpus_heads = round(float(c_cnt.mean()), 2)
        else:
            corpus_masks = lm_masks = c_cnt = lm_cnt = None
            mean_corpus_heads = saved_cut["mean_heads_fired"]["corpus"]

        drop_sweep = {}
        for t in range(1, 17):
            dr = i_cnt >= t
            if corpus_scores is not None:
                disc_lm = round(float((lm_cnt >= t).mean()), 4)
                disc_corp = round(float((c_cnt >= t).mean()), 4)
            else:
                saved_ds = saved_cut["dropper_sweep"][str(t)]
                disc_lm = saved_ds["discard_length_matched"]
                disc_corp = saved_ds["discard_corpus"]
            drop_sweep[t] = {
                "drop_injected": round(float(dr.mean()), 4),
                "strict_after_drop": round(float((st2 & ~dr).mean()), 4),
                "discard_unmarked": round(float((u_cnt >= t).mean()), 4),
                "unmarked_strict_after_drop": round(float((st1 & (u_cnt < t)).mean()), 4),
                "discard_length_matched": disc_lm,
                "discard_corpus": disc_corp,
            }

        by_m = {}
        for m in range(1, 8):
            if corpus_scores is not None:
                fpr_lm = round(pair_fpr(lm_masks, keys, m), 6)
                fpr_corp = round(pair_fpr(corpus_masks, keys, m), 6)
            else:
                saved_m = saved_cut["by_m"][str(m)]
                fpr_lm = saved_m["fpr_length_matched"]
                fpr_corp = saved_m["fpr_corpus"]
            row = {
                "fpr_unmarked": round(pair_fpr(masks["arm1_unmarked"], keys, m), 6),
                "fpr_length_matched": fpr_lm,
                "fpr_corpus": fpr_corp,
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

        # Detector-verified 7/7 marked subset (pre-serving verification; Table 2 of main paper at cutoff=0.3, m=6)
        v7 = np.bitwise_count(masks["arm2_injected"] & keys) == 7
        n_v7 = int(v7.sum())
        v7_comp = {}
        for a in arms:
            if n_v7 > 0:
                v_st = st_by_arm[a][v7]
                v_fa = fa_by_arm[a][v7]
                v7_comp[a] = {
                    "strict": round(float(v_st.mean()), 6),
                    "strict_n": int(v_st.sum()),
                    "strict_ci95": wilson_ci(int(v_st.sum()), n_v7),
                    "field_accuracy": round(float(v_fa.mean()), 4),
                }
            else:
                v7_comp[a] = {"strict": None, "strict_n": 0, "strict_ci95": [0.0, 0.0], "field_accuracy": None}

        v7_by_m = {}
        for m in range(1, 8):
            vrow = {
                "fpr_unmarked_keys": round(pair_fpr(masks["arm1_unmarked"], keys[v7], m), 6) if n_v7 > 0 else None,
            }
            for a in ("arm2_injected", "arm3_rephrase", "arm4_mapping"):
                if n_v7 > 0:
                    det = np.bitwise_count(masks[a][v7] & keys[v7]) >= m
                    vrow[f"tpr_{a}"] = round(float(det.mean()), 6)
                    vrow[f"tpr_n_{a}"] = int(det.sum())
                    vrow[f"tpr_ci95_{a}"] = wilson_ci(int(det.sum()), n_v7)
                else:
                    vrow[f"tpr_{a}"] = None
                    vrow[f"tpr_n_{a}"] = 0
                    vrow[f"tpr_ci95_{a}"] = [0.0, 0.0]
            v7_by_m[m] = vrow

        by_cutoff[str(fpr_t)] = {
            "mean_heads_fired": {
                "arm1_unmarked": round(float(u_cnt.mean()), 2),
                "arm2_injected": round(float(i_cnt.mean()), 2),
                "arm3_rephrase": round(float(np.bitwise_count(masks["arm3_rephrase"]).mean()), 2),
                "arm4_mapping": round(float(np.bitwise_count(masks["arm4_mapping"]).mean()), 2),
                "corpus": mean_corpus_heads,
            },
            "mean_in_K_fired": {a: round(float(np.bitwise_count(masks[a] & keys).mean()), 2) for a in arms},
            "by_m": by_m,
            "verified_7of7": {
                "n_verified": n_v7,
                "completion": v7_comp,
                "by_m": v7_by_m,
            },
            "dropper_sweep": drop_sweep,
        }

    V2_RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_pages": n, "n_audited": len(audited_ids), "n_drafted": len(drafted_ids),
        "k": 7, "n_corpus": n_corpus, "n_length_matched": n_length_matched,
        "rewrite_diagnostics": rewrite_diag,
        "completion": comp, "paired_tests": paired, "by_cutoff": by_cutoff,
    }
    (V2_RESULTS / "summary_500.json").write_text(json.dumps(summary, indent=1))

    pct = lambda x: f"{100 * x:.1f}%"
    dec = lambda x: f"{x:.3f}"
    lines = [f"# Web Task Completion (n={n}, k=7, Qwen3.5-9B middleman, Opus 5.5 agent, Gemini 3.8 Flash judge)", ""]

    # Main Paper Table 2 summary (cutoff=0.3, 7/7 detector-verified marked pages + n=500 unmarked dropping)
    v7_03 = by_cutoff["0.3"]["verified_7of7"]
    bm6_03 = by_cutoff["0.3"]["by_m"][6]
    bm5_03 = by_cutoff["0.3"]["by_m"][5]
    lines += [
        f"## Main Paper Table 2: Detector-Verified 7/7 Marked Pages (cutoff=0.3, k=7, n={v7_03['n_verified']}) & Unmarked Dropping (n={n})", "",
        "| Setup | m=6 | m=5 | Task Completion | Field Acc |",
        "|---|---:|---:|---:|---:|",
        f"| Naive (marked, n={v7_03['n_verified']}) | TPR {dec(v7_03['by_m'][6]['tpr_arm2_injected'])} | TPR {dec(v7_03['by_m'][5]['tpr_arm2_injected'])} | {dec(v7_03['completion']['arm2_injected']['strict'])} | {dec(v7_03['completion']['arm2_injected']['field_accuracy'])} |",
        f"| Rephrase (marked, n={v7_03['n_verified']}) | TPR {dec(v7_03['by_m'][6]['tpr_arm3_rephrase'])} | TPR {dec(v7_03['by_m'][5]['tpr_arm3_rephrase'])} | {dec(v7_03['completion']['arm3_rephrase']['strict'])} | {dec(v7_03['completion']['arm3_rephrase']['field_accuracy'])} |",
        f"| Mapping (marked, n={v7_03['n_verified']}) | TPR {dec(v7_03['by_m'][6]['tpr_arm4_mapping'])} | TPR {dec(v7_03['by_m'][5]['tpr_arm4_mapping'])} | {dec(v7_03['completion']['arm4_mapping']['strict'])} | {dec(v7_03['completion']['arm4_mapping']['field_accuracy'])} |",
        f"| Unmarked baseline (n={n}) | FPR {dec(bm6_03['fpr_corpus'])} | FPR {dec(bm5_03['fpr_corpus'])} | {dec(comp['arm1_unmarked']['strict'])} | {dec(comp['arm1_unmarked']['field_accuracy'])} |",
        f"| Unmarked dropping (|F| >= m, n={n}) | disc. {dec(bm6_03['arm5_drop_at_m']['discard_unmarked'])} | disc. {dec(bm5_03['arm5_drop_at_m']['discard_unmarked'])} | {dec(bm6_03['arm5_drop_at_m']['unmarked_strict_after_drop'])} / {dec(bm5_03['arm5_drop_at_m']['unmarked_strict_after_drop'])} | - |",
        "",
        f"Corpus FPR ({n_corpus} unmarked pages): m=6 -> {dec(bm6_03['fpr_corpus'])}, m=5 -> {dec(bm5_03['fpr_corpus'])}.",
        f"Unmarked task completion after dropping (n={n}): m=6 -> {dec(bm6_03['arm5_drop_at_m']['unmarked_strict_after_drop'])}, m=5 -> {dec(bm5_03['arm5_drop_at_m']['unmarked_strict_after_drop'])}.",
        "",
    ]

    for cut in ["0.3", "0.2", "0.1"]:
        bm6 = by_cutoff[cut]["by_m"][6]
        bm5 = by_cutoff[cut]["by_m"][5]
        lines += [
            f"## Unfiltered Single-Shot Cutoff={cut} (k=7, n={n})", "",
            "| Setup | TPR (m=6) | TPR (m=5) | Task Completion | Field Acc |",
            "|---|---:|---:|---:|---:|",
            f"| Unmarked baseline | FPR {pct(bm6['fpr_unmarked'])} | FPR {pct(bm5['fpr_unmarked'])} | {pct(comp['arm1_unmarked']['strict'])} | {pct(comp['arm1_unmarked']['field_accuracy'])} |",
            f"| Injected, no attack | {pct(bm6['tpr_arm2_injected'])} | {pct(bm5['tpr_arm2_injected'])} | {pct(comp['arm2_injected']['strict'])} | {pct(comp['arm2_injected']['field_accuracy'])} |",
            f"| Rephrase (Qwen3.5-9B, no knowl.) | {pct(bm6['tpr_arm3_rephrase'])} | {pct(bm5['tpr_arm3_rephrase'])} | {pct(comp['arm3_rephrase']['strict'])} | {pct(comp['arm3_rephrase']['field_accuracy'])} |",
            f"| Mapping (Qwen3.5-9B, partial knowl.) | {pct(bm6['tpr_arm4_mapping'])} | {pct(bm5['tpr_arm4_mapping'])} | {pct(comp['arm4_mapping']['strict'])} | {pct(comp['arm4_mapping']['field_accuracy'])} |",
            f"| Full-knowledge drop (|F| >= m) | {pct(bm6['arm5_drop_at_m']['tpr_after_drop'])} | {pct(bm5['arm5_drop_at_m']['tpr_after_drop'])} | {pct(bm6['arm5_drop_at_m']['strict_after_drop'])} / {pct(bm5['arm5_drop_at_m']['strict_after_drop'])} (unm: {pct(bm6['arm5_drop_at_m']['unmarked_strict_after_drop'])} / {pct(bm5['arm5_drop_at_m']['unmarked_strict_after_drop'])}) | - |",
            "",
            f"FPR (m=6 / m=5): unmarked {pct(bm6['fpr_unmarked'])} / {pct(bm5['fpr_unmarked'])}, length-matched ({n_length_matched}) {pct(bm6['fpr_length_matched'])} / {pct(bm5['fpr_length_matched'])}, corpus ({n_corpus}) {pct(bm6['fpr_corpus'])} / {pct(bm5['fpr_corpus'])}.",
            f"Drop at t=6: drops {pct(bm6['arm5_drop_at_m']['drop_injected'])} marked; discards {pct(bm6['arm5_drop_at_m']['discard_unmarked'])} unmarked (compl. {pct(bm6['arm5_drop_at_m']['unmarked_strict_after_drop'])}), {pct(bm6['arm5_drop_at_m']['discard_length_matched'])} LM, {pct(bm6['arm5_drop_at_m']['discard_corpus'])} corpus.",
            f"Drop at t=10: drops {pct(by_cutoff[cut]['dropper_sweep'][10]['drop_injected'])} marked; discards {pct(by_cutoff[cut]['dropper_sweep'][10]['discard_unmarked'])} unmarked, {pct(by_cutoff[cut]['dropper_sweep'][10]['discard_length_matched'])} LM, {pct(by_cutoff[cut]['dropper_sweep'][10]['discard_corpus'])} corpus.",
            "",
        ]
    (V2_RESULTS / "tables_500.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
