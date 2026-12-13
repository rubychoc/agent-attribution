"""Step 5b: attribution rates, the drop arm, and the summary table.

Vendor rule (knows K):     |fired ∩ K| >= m
Adversary rule (Arm 5):    |fired|     >= m   -> page dropped, completion 0

The page set is every page whose injection passed; a page whose wrapper or
agent produced nothing counts as not attributed and not completed, so all
arms share one denominator.

FPR is the vendor rule on unmarked inputs, scored against every one of the
50 keys (pairs), from four pools:
  unmarked         the 50 originals (arm1 x_in)
  length-matched   20 corpus pages nearest in HTML length to each injected
                   page, already scored in semantic_canaries/scores
  corpus           every scored corpus page (~200k)
  wrapped          the 50 originals after each wrapper

    python analyze.py --m 6 --fpr-target 0.01
"""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
TOPICAL = _HERE.parent / "semantic_canaries"
sys.path.insert(0, str(TOPICAL))
import labels as L  # noqa: E402

DATA = _HERE / "data"
RESULTS = _HERE / "results"
CORPUS_SCORES = Path(os.environ.get("TOPICAL_CORPUS_SCORES", TOPICAL / "scores"))
KFILES = Path(os.environ.get("TOPICAL_KFILES", _HERE.parent / "datasets" / "semantic_canaries" / "k_semantics"))
N_LENGTH_MATCH = 20


def bits(fired: np.ndarray) -> np.ndarray:
    return (fired.astype(np.uint32) << np.arange(fired.shape[1], dtype=np.uint32)).sum(1).astype(np.uint32)


def load(prefix: Path, th: np.ndarray) -> dict[str, int]:
    scores = np.load(L.with_ext(prefix, ".npy")).astype(np.float32)
    ids = json.loads(L.with_ext(prefix, ".ids.json").read_text())
    return dict(zip(ids, bits(scores >= th).tolist()))


def pair_fpr(neg: np.ndarray, keys: np.ndarray, m: int) -> float:
    if len(neg) == 0:
        return float("nan")
    hits = 0
    for start in range(0, len(neg), 4096):
        block = neg[start:start + 4096, None] & keys[None, :]
        hits += int((np.bitwise_count(block) >= m).sum())
    return hits / (len(neg) * len(keys))


def length_matched(injected: dict, exclude: set, neg: dict) -> np.ndarray:
    lengths = json.loads((DATA / "corpus_lengths.json").read_text())
    ids = np.array([i for i in neg if i in lengths and i not in exclude])
    lens = np.array([lengths[i] for i in ids])
    order = np.argsort(lens)
    chosen = set()
    for rec in injected.values():
        pos = np.searchsorted(lens[order], len(rec["html"]))
        lo = max(0, pos - N_LENGTH_MATCH // 2)
        chosen |= set(ids[order[lo:lo + N_LENGTH_MATCH]].tolist())
    return np.array([neg[i] for i in sorted(chosen)], dtype=np.uint32), len(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--fpr-target", type=float, default=0.01)
    ap.add_argument("--variant", default="", help="injection variant suffix, e.g. _nofab")
    args = ap.parse_args()
    v = args.variant
    th = np.array(L.thresholds(args.fpr_target))

    injected = {r["id"]: r for r in map(json.loads, (DATA / f"injected_k{args.k}{v}.jsonl").open())
                if r["html"]}
    page_ids = sorted(injected)
    keys = np.array(L.masks([injected[i]["semantics"] for i in page_ids]), dtype=np.uint32)

    fired = {name: load(DATA / "scores" / name, th) for name in
             ["arm1", f"arm2{v}", f"arm3{v}", f"arm4{v}",
              "unmarked.no_knowledge", "unmarked.partial_knowledge"]
             if L.with_ext(DATA / "scores" / name, ".npy").exists()}
    grades = json.loads((DATA / "grades.json").read_text())
    if v:  # the variant's arms 2-4 stand in for the plain names below; arm1 is shared
        for a in (2, 3, 4):
            if f"arm{a}{v}" in fired:
                fired[f"arm{a}"] = fired.pop(f"arm{a}{v}")
            grades[f"arm{a}"] = grades.get(f"arm{a}{v}", {})

    corpus = {}
    for shard in sorted(CORPUS_SCORES.glob("neg.*.npy")):
        corpus |= load(shard.with_suffix(""), th)
    exclude = set(page_ids)
    for k in (3, 5, 7, 9, 11):
        for name in (f"{k}_semantics.json", f"{k}_semantics.json.gz"):
            kf = KFILES / name
            if kf.exists():
                raw = kf.read_bytes()
                text = gzip.decompress(raw).decode("utf-8") if name.endswith(".gz") else raw.decode("utf-8")
                exclude |= {r["id"] for r in json.loads(text)}
                break
    corpus_neg = np.array([v for i, v in corpus.items() if i not in exclude], dtype=np.uint32)
    lm_neg, n_lm = length_matched(injected, exclude, corpus)

    def arr(name):
        return np.array([fired[name].get(i, 0) for i in page_ids], dtype=np.uint32)

    def vendor(name, m):
        f = arr(name)
        return float((np.bitwise_count(f & keys) >= m).mean())

    def purpose(arm, dropped=None):
        """sector, core_offerings and target_audience all right: 'what the site is for'."""
        g = grades.get(arm, {})
        ok = [all(g.get(i, {}).get(f) for f in ("sector", "core_offerings", "target_audience"))
              for i in page_ids]
        if dropped is not None:
            ok = [o and not d for o, d in zip(ok, dropped)]
        return float(np.mean(ok))

    def adversary_win(arm, m, input_name, dropped=None):
        """Undetected by the vendor AND the dossier is a strict pass: both bars beaten."""
        detected = np.bitwise_count(arr(input_name) & keys) >= m
        g = grades.get(arm, {})
        strict = np.array([bool(g.get(i, {}).get("strict")) for i in page_ids])
        win = ~detected & strict
        if dropped is not None:
            win &= ~np.asarray(dropped)
        return float(win.mean())

    def completion(arm, dropped=None):
        g = grades.get(arm, {})
        strict = [bool(g.get(i, {}).get("strict")) for i in page_ids]
        acc = [g.get(i, {}).get("field_accuracy", 0.0) for i in page_ids]
        if dropped is not None:
            strict = [s and not d for s, d in zip(strict, dropped)]
            acc = [0.0 if d else a for a, d in zip(acc, dropped)]
        return float(np.mean(strict)), float(np.mean(acc))

    sweep = {}
    for m in range(1, args.k + 1):
        drop = np.bitwise_count(arr("arm2")) >= m
        sweep[m] = {
            **{f"tpr_arm{a}": vendor(f"arm{a}", m) for a in (2, 3, 4) if f"arm{a}" in fired},
            "fpr_unmarked": pair_fpr(arr("arm1"), keys, m),
            "fpr_length_matched": pair_fpr(lm_neg, keys, m),
            "fpr_corpus": pair_fpr(corpus_neg, keys, m),
            **{f"fpr_wrapped_{adv}": pair_fpr(arr(f"unmarked.{adv}"), keys, m)
               for adv in ("no_knowledge", "partial_knowledge") if f"unmarked.{adv}" in fired},
            "drop_injected": float(drop.mean()),
            "discard_unmarked": float((np.bitwise_count(arr("arm1")) >= m).mean()),
            "discard_length_matched": float((np.bitwise_count(lm_neg) >= m).mean()),
            "discard_corpus": float((np.bitwise_count(corpus_neg) >= m).mean()),
            "arm5_strict_field": completion("arm2", drop.tolist()),
            **{f"win_arm{a}": adversary_win(f"arm{a}", m, f"arm{a}") for a in (2, 3, 4)
               if f"arm{a}" in fired},
            "win_arm5": adversary_win("arm2", m, "arm2", drop.tolist()),
            **{f"purpose_arm{a}": purpose(f"arm{a}") for a in (1, 2, 3, 4)},
            "purpose_arm5": purpose("arm2", drop.tolist()),
        }

    s = sweep[args.m]
    rows = [
        ("1. Unmarked baseline", "-", completion("arm1"), s["purpose_arm1"], "-"),
        ("2. Injected, no wrapper", s.get("tpr_arm2"), completion("arm2"), s["purpose_arm2"], s.get("win_arm2")),
        ("3. Rephrase (no knowledge)", s.get("tpr_arm3"), completion("arm3"), s["purpose_arm3"], s.get("win_arm3")),
        ("4. Mapping (partial knowledge)", s.get("tpr_arm4"), completion("arm4"), s["purpose_arm4"], s.get("win_arm4")),
        ("5. Drop (full knowledge)", 0.0, s["arm5_strict_field"], s["purpose_arm5"], s["win_arm5"]),
    ]
    pct = lambda x: "-" if x in ("-", None) else f"{100 * x:.1f}%"
    table = [f"k={args.k}{v}, m={args.m}, per-head thresholds at fpr={args.fpr_target}, "
             f"n={len(page_ids)} pages", "",
             "| Arm | Vendor TPR | Strict completion | Field accuracy | Site purpose right | Adversary wins (undetected and task passed) |",
             "|---|---|---|---|---|---|"]
    table += [f"| {name} | {pct(tpr)} | {pct(c[0])} | {pct(c[1])} | {pct(p)} | {pct(w)} |"
              for name, tpr, c, p, w in rows]
    table += ["", f"FPR unmarked (50 x 50 pairs): {pct(s['fpr_unmarked'])}; "
              f"length-matched ({n_lm} pages): {pct(s['fpr_length_matched'])}; "
              f"corpus ({len(corpus_neg)}): {pct(s['fpr_corpus'])}",
              f"FPR wrapped unmarked: rephrase {pct(s.get('fpr_wrapped_no_knowledge'))}, "
              f"mapping {pct(s.get('fpr_wrapped_partial_knowledge'))}",
              f"Arm 5: drops {pct(s['drop_injected'])} of injected pages; discards "
              f"{pct(s['discard_unmarked'])} of the unmarked originals, "
              f"{pct(s['discard_length_matched'])} length-matched, {pct(s['discard_corpus'])} corpus"]

    RESULTS.mkdir(exist_ok=True)
    tag = f"k{args.k}{v}_m{args.m}_fpr{args.fpr_target}"
    (RESULTS / f"summary_{tag}.json").write_text(json.dumps(
        {"k": args.k, "m": args.m, "fpr_target": args.fpr_target, "n_pages": len(page_ids),
         "n_length_matched": n_lm, "n_corpus": len(corpus_neg), "by_m": sweep}, indent=1))
    (RESULTS / f"table_{tag}.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
