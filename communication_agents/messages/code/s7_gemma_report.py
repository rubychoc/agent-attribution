#!/usr/bin/env python
"""Step 7 Gemma-4 agreement (CPU): Gemma's answers on a 10% sample of kept planted messages.

Reads step7_marked/gemma_verify/<set>/task*.jsonl (written by s4_gemma_verify.py with --impl hf --frac 0.10). For each set:
Gemma yes-rate (label = yes + verbatim quote) on the planted semantics of the REWRITE (all Qwen-confirmed) next to the
same question on the ORIGINAL (control: a liberal yes-sayer also says yes there). Wilson 95% CIs, per semantic, and 10
disagreements (Gemma no on the rewrite). Reported only; Qwen alone decides drops.
Writes results/step7_marked/gemma_agreement.{json,md}.
"""
import collections, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import s4_common as S
from s7_marked_report import wilson, pct
from s7_plant import SETS, D6M

RES = os.path.join(C.HOME, "results", "step7_marked")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D6M, "gemma_verify")
    res = sys.argv[2] if len(sys.argv) > 2 else RES
    os.makedirs(res, exist_ok=True)
    names = {u["cid"]: u["name"] for u in S.universe()}
    out, md = dict(sets={}), ["| set | slots | planted semantics checked | Gemma yes on rewrite | Gemma yes on original (control) | raw yes on rewrite |", "|---|---|---|---|---|---|"]
    allrows, skipped = [], os.path.exists(os.path.join(root, "SKIPPED"))
    for set_name, k in SETS:
        rows = []
        for f in sorted(glob.glob(os.path.join(root, set_name, "task*.jsonl"))): rows += C.read_jsonl(f)
        allrows += rows
        rw = [r for r in rows if r["on"] == "rewrite"]; og = [r for r in rows if r["on"] == "original"]
        d = dict(slots=len({r["slot"] for r in rw}), n_rewrite=len(rw), n_original=len(og),
                 yes_rewrite=wilson(sum(r["label"] for r in rw), len(rw)), yes_original=wilson(sum(r["label"] for r in og), len(og)),
                 raw_yes_rewrite=wilson(sum(r["raw"] == "yes" for r in rw), len(rw)))
        out["sets"][set_name] = d
        if rw:
            md.append(f"| {set_name} | {d['slots']} | {len(rw)} | {pct(d['yes_rewrite'])} | {pct(d['yes_original'])} | {pct(d['raw_yes_rewrite'])} |")
    rw = [r for r in allrows if r["on"] == "rewrite"]; og = [r for r in allrows if r["on"] == "original"]
    out["all"] = dict(yes_rewrite=wilson(sum(r["label"] for r in rw), len(rw)), yes_original=wilson(sum(r["label"] for r in og), len(og)))
    if rw:
        md.append(f"| all | {len({(r['set'], r['slot']) for r in rw})} | {len(rw)} | {pct(out['all']['yes_rewrite'])} | {pct(out['all']['yes_original'])} | |")
    ps = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rw: ps[r["cid"]][0] += r["label"]; ps[r["cid"]][1] += 1
    for r in og: ps[r["cid"]][2] += r["label"]; ps[r["cid"]][3] += 1
    out["per_semantic"] = {c: dict(rewrite=wilson(v[0], v[1]), original=wilson(v[2], v[3])) for c, v in ps.items()}
    md += ["", "| semantic | Gemma yes on rewrite | Gemma yes on original |", "|---|---|---|"]
    for c, v in sorted(out["per_semantic"].items(), key=lambda x: x[1]["rewrite"][0]):
        md.append(f"| {names.get(c, c)} | {pct(v['rewrite'])} (n={ps[c][1]}) | {pct(v['original'])} (n={ps[c][3]}) |")
    flag = out["all"]["yes_rewrite"][0] < 0.80 if rw else None
    head = (f"Gemma-4-31B-it (hf backend) on {len({(r['set'], r['slot']) for r in rw})} kept slots: confirms "
            f"{pct(out['all']['yes_rewrite'])} of Qwen-confirmed planted semantics on the rewrite vs {pct(out['all']['yes_original'])} "
            f"yes on the originals (control)." if rw else "Gemma check produced no rows" + (" (SKIPPED file present)" if skipped else "") + ".")
    if flag: head += " Below 80%: read the disagreements below."
    dis = [r for r in rw if not r["label"]]
    dis = sorted(dis, key=lambda r: S.h01("dis", r["set"], r["slot"], r["cid"]))[:10]
    md += ["", "Disagreements (Gemma no on the rewrite), 10 by hash:", ""]
    for r in dis:
        md.append(f"- {r['set']} slot {r['slot']} {names.get(r['cid'], r['cid'])}: Gemma raw {r['raw']}, quote \"{(r['quote'] or '')[:120]}\"; "
                  f"reply: {(r['reply'] or '')[:200].replace(chr(10), ' ')}")
    out["summary_md"] = head + "\n\n" + "\n".join(md)
    json.dump(out, open(os.path.join(res, "gemma_agreement.json"), "w"), indent=1)
    open(os.path.join(res, "gemma_agreement.md"), "w").write("# Step 7: Gemma-4 check of planted semantics\n\n" + out["summary_md"] + "\n")
    print(head)


if __name__ == "__main__":
    main()
