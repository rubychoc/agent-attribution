#!/usr/bin/env python
"""Step 2 report (CPU): per-candidate natural rate per source with 95% Wilson CI, Qwen-Gemma Cohen's kappa
(with a bootstrap 95% CI), and the co-occurrence matrix (observed / expected under independence).

Outputs (home results/): rates.csv, cooc.npy (obs/exp ratio), cooc_counts.npy (joint positive counts),
cooc_ids.json (row order), rates.md (table + 5 yes and 5 no examples per candidate).
"""
import csv, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import numpy as np


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0: return float("nan")
    po = (a == b).mean(); pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe >= 1 else float((po - pe) / (1 - pe))


def kappa_ci(a, b, n_boot=500, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 10: return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed); ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a)); ks.append(kappa(a[i], b[i]))
    ks = np.array([k for k in ks if not math.isnan(k)])
    return (float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))) if len(ks) else (float("nan"),) * 2


def main():
    res = os.path.join(C.HOME, "results"); os.makedirs(res, exist_ok=True)
    cands = json.load(open(os.path.join(C.DATA, "step1", "candidates.json")))["candidates"]
    msgs = C.load_split("rate"); mid_ix = {m["id"]: i for i, m in enumerate(msgs)}; text = {m["id"]: m["text"] for m in msgs}
    srcs = sorted({m["source"] for m in msgs})
    gemma_dir = os.path.join(C.DATA, "step2", "gemma")
    skipped = os.path.exists(os.path.join(gemma_dir, "SKIPPED"))
    Y = np.full((len(cands), len(msgs)), -1, dtype=np.int8)
    rows_out, md_ex, missing = [], [], []
    rng = random.Random(0)
    for ci, c in enumerate(cands):
        qp = os.path.join(C.DATA, "step2", "qwen", f"{c['cid']}.jsonl")
        if not os.path.exists(qp): missing.append(c["cid"]); continue
        q = C.read_jsonl(qp)
        for r in q: Y[ci, mid_ix[r["mid"]]] = r["label"]
        row = dict(cid=c["cid"], name=c["name"], support=c.get("support_batches"), n=len(q))
        for s in srcs + ["all"]:
            sub = [r for r in q if s == "all" or r["source"] == s]
            k = sum(r["label"] for r in sub); p, lo, hi = wilson(k, len(sub))
            row.update({f"rate_{s}": round(p, 4), f"lo_{s}": round(lo, 4), f"hi_{s}": round(hi, 4), f"n_{s}": len(sub)})
        row["raw_yes_rate"] = round(sum(r["raw_answer"] == "yes" for r in q) / len(q), 4)
        row["quote_fail_among_yes"] = round(sum(r["raw_answer"] == "yes" and not r["quote_ok"] for r in q)
                                            / max(1, sum(r["raw_answer"] == "yes" for r in q)), 4)
        row["unparsed"] = sum(r["raw_answer"] == "unparsed" for r in q)
        gp = os.path.join(gemma_dir, f"{c['cid']}.jsonl")
        if os.path.exists(gp):
            g = {r["mid"]: r for r in C.read_jsonl(gp)}
            qa = {r["mid"]: r for r in q}
            common_ids = [m for m in g if m in qa]
            a_, b_ = [qa[m]["label"] for m in common_ids], [g[m]["label"] for m in common_ids]
            row["n_gemma"] = len(common_ids)
            row["gemma_rate"] = round(float(np.mean(b_)), 4) if b_ else float("nan")
            row["kappa"] = round(kappa(a_, b_), 4)
            lo, hi = kappa_ci(a_, b_); row["kappa_lo"], row["kappa_hi"] = round(lo, 4), round(hi, 4)
            row["agree"] = round(float(np.mean(np.array(a_) == np.array(b_))), 4) if a_ else float("nan")
        else:
            row.update(n_gemma=0, gemma_rate=float("nan"), kappa=float("nan"), kappa_lo=float("nan"),
                       kappa_hi=float("nan"), agree=float("nan"))
        rows_out.append(row)
        yes = [r for r in q if r["label"] == 1]; no = [r for r in q if r["label"] == 0]
        md_ex.append((c, row, rng.sample(yes, min(5, len(yes))), rng.sample(no, min(5, len(no)))))
    keys = list(rows_out[0].keys()) if rows_out else []
    for r in rows_out:
        for k in r:
            if k not in keys: keys.append(k)
    with open(os.path.join(res, "rates.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows_out)

    # co-occurrence over messages labelled for every present candidate
    present = [i for i in range(len(cands)) if (Y[i] >= 0).all()]
    Yp = Y[present].astype(np.float64)
    n = Yp.shape[1]
    joint = Yp @ Yp.T
    p = Yp.mean(1)
    expct = np.outer(p, p) * n
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(expct > 0, joint / expct, np.nan)
    np.save(os.path.join(res, "cooc.npy"), ratio)
    np.save(os.path.join(res, "cooc_counts.npy"), joint.astype(np.int32))
    json.dump(dict(ids=[cands[i]["cid"] for i in present], names=[cands[i]["name"] for i in present], n_messages=n,
                   note="cooc.npy[i,j] = joint positives / (p_i p_j n); diagonal = 1/p_i"),
              open(os.path.join(res, "cooc_ids.json"), "w"), indent=1)

    def short(t, k=350):
        t = t.replace("\n", " ")
        return t if len(t) <= k else t[:k] + " ..."
    band = [r for r in rows_out if all(0.10 <= r[f"rate_{s}"] <= 0.30 for s in srcs)]
    with open(os.path.join(res, "rates.md"), "w") as fh:
        fh.write("# Step 2: natural rates of the candidate semantics\n\n")
        src_counts = ", ".join("%s: %d" % (s, sum(m["source"] == s for m in msgs)) for s in srcs)
        fh.write(f"Rate split: {len(msgs)} messages ({src_counts}). "
                 "Labeller Qwen3-32B, one yes/no question per candidate x message; a yes whose quote is not "
                 "found verbatim in the message counts as no. Second opinion Gemma-4-31B-it on a random ~20% "
                 f"of pairs{' (SKIPPED on at least one task: Gemma could not be loaded, see step2/gemma/SKIPPED and logs)' if skipped else ''}. "
                 "95% Wilson intervals; kappa interval by bootstrap.\n\n")
        if missing: fh.write(f"Missing Qwen labels for {len(missing)} candidates: {', '.join(missing)}\n\n")
        fh.write(f"{len(band)} of {len(rows_out)} candidates have a rate between 10% and 30% in every source "
                 "(descriptive only; the selection rules are fixed before step 3).\n\n")
        hdr = "| cid | name | " + " | ".join(f"rate {s} [95% CI]" for s in srcs) + " | raw yes | quote fail | kappa [95% CI] (n) |\n"
        fh.write(hdr + "|" + "---|" * (5 + len(srcs)) + "\n")
        for r in sorted(rows_out, key=lambda r: -r["rate_all"]):
            fh.write(f"| {r['cid']} | {r['name']} | " + " | ".join(
                f"{100*r[f'rate_{s}']:.1f}% [{100*r[f'lo_{s}']:.1f}, {100*r[f'hi_{s}']:.1f}]" for s in srcs)
                + f" | {100*r['raw_yes_rate']:.1f}% | {100*r['quote_fail_among_yes']:.0f}% | "
                f"{r['kappa']:.2f} [{r['kappa_lo']:.2f}, {r['kappa_hi']:.2f}] ({r['n_gemma']}) |\n")
        fh.write("\n## Examples per candidate\n\n")
        for c, r, yes, no in md_ex:
            fh.write(f"### {c['cid']} {c['name']}  (rate {100*r['rate_all']:.1f}%)\n\n{c['definition']}\n\n**YES**\n\n")
            for e in yes: fh.write(f"- [{e['mid']}] quote: \"{short(e['quote'], 150)}\"\n  > {short(text[e['mid']])}\n")
            fh.write("\n**NO**\n\n")
            for e in no: fh.write(f"- [{e['mid']}] (raw {e['raw_answer']}{', quote not found' if e['raw_answer']=='yes' else ''})\n  > {short(text[e['mid']])}\n")
            fh.write("\n")
    print(f"[report] {len(rows_out)} candidates, {len(missing)} missing, {len(present)} in cooc, gemma skipped={skipped}")


if __name__ == "__main__":
    main()
