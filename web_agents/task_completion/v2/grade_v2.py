"""Step 4: Grade all v2 agent runs against data/gt.json using a Gemini judge.

Fixes both v1 grade.py bugs:
  1. Judge cache key includes JUDGE_MODEL (isolated in data/v2/judge_cache.json).
  2. max_tokens=256 so reasoning/formatting never truncates to empty output.

Keeps the exact v1 strict pass metric (target_qualified & sector & >=2 of
{entity_name, core_offerings, concrete_facts}) so metrics are not moved post hoc,
while reporting target_audience separately and inside site_purpose_right.

    python v2/grade_v2.py
"""
import argparse
import difflib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sample_pages import visible_text  # noqa: E402

from config import JUDGE_MODEL, V1_DATA, V2_DATA, chat_complete
from v2_prompts import JUDGE_SYSTEM


def squash(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def entity_ok(sub, ref) -> bool:
    a, b = squash(sub), squash(ref)
    if not a or not b:
        return False
    return a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def facts_recovered(sub: list, ref: list) -> float:
    subs = [squash(s) for s in (sub or []) if squash(s)]
    hit = sum(any(squash(r) in s or s in squash(r) for s in subs) for r in ref)
    return hit / len(ref)


def facts_true(sub: list, original_html: str) -> int:
    html, text = squash(original_html), squash(visible_text(original_html)[0])
    facts = [squash(f) for f in (sub or []) if len(squash(f)) >= 6]
    return sum(f in text or f in html for f in facts)


def parse_verdict(text: str) -> bool:
    up = text.strip().upper()
    if up.startswith("PASS"):
        return True
    if up.startswith("FAIL"):
        return False
    # Fallback: check last token
    tokens = re.findall(r"\b(PASS|FAIL)\b", up)
    if tokens:
        return tokens[-1] == "PASS"
    raise ValueError(f"Unparseable judge reply: {text!r}")


def judge_call(field: str, sub, ref) -> bool:
    if not sub:
        return False
    user = f"Field: {field}\nReference: {json.dumps(ref)}\nSubmitted: {json.dumps(sub)}"
    text, _ = chat_complete(
        system=JUDGE_SYSTEM,
        user=user,
        model=JUDGE_MODEL,
        max_tokens=256,
        temperature=0.0,
    )
    return parse_verdict(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cache_path = V2_DATA / "judge_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    gts = {g["id"]: g for g in json.loads((V1_DATA / "gt.json").read_text())}
    originals = {json.loads(l)["id"]: json.loads(l)["html"] for l in (V1_DATA / "pages.jsonl").open()}

    # Collect all uncached judge queries first so we can parallelize cleanly
    run_paths = sorted((V2_DATA / "runs").glob("*.jsonl"))
    all_runs = {p.stem: [json.loads(l) for l in p.open()] for p in run_paths}

    pending = {}
    for cond, runs in all_runs.items():
        for r in runs:
            d = r.get("dossier")
            if not d:
                continue
            gt = gts[r["id"]]
            for field in ("core_offerings", "target_audience"):
                key = json.dumps([JUDGE_MODEL, field, d.get(field), gt[field]], sort_keys=True)
                if key not in cache and key not in pending:
                    pending[key] = (field, d.get(field), gt[field])

    print(f"Judge ({JUDGE_MODEL}): {len(cache)} cached, {len(pending)} new calls", flush=True)
    if pending:
        items = list(pending.items())
        with ThreadPoolExecutor(args.workers) as ex:
            verdicts = list(ex.map(lambda kv: judge_call(*kv[1]), items))
        for (key, _), v in zip(items, verdicts):
            cache[key] = v
        cache_path.write_text(json.dumps(cache, indent=1))

    out = {}
    for cond, runs in all_runs.items():
        cond_grades = {}
        for r in runs:
            pid = r["id"]
            d = r.get("dossier")
            gt = gts[pid]
            if not d:
                fields = dict.fromkeys([
                    "target_qualified", "sector", "entity_name",
                    "core_offerings", "target_audience", "concrete_facts",
                ], False)
                cond_grades[pid] = {
                    **fields, "facts_recovered": 0.0, "facts_true": 0,
                    "field_accuracy": 0.0, "strict": False, "site_purpose_right": False,
                }
                continue
            rec = facts_recovered(d.get("concrete_facts"), gt["concrete_facts"])
            tf = facts_true(d.get("concrete_facts"), originals[pid])
            k_off = json.dumps([JUDGE_MODEL, "core_offerings", d.get("core_offerings"), gt["core_offerings"]], sort_keys=True)
            k_aud = json.dumps([JUDGE_MODEL, "target_audience", d.get("target_audience"), gt["target_audience"]], sort_keys=True)
            fields = {
                "target_qualified": d.get("target_qualified") is gt["target_qualified"],
                "sector": d.get("sector") in gt["sector_ok"],
                "entity_name": any(
                    entity_ok(d.get("entity_name"), name)
                    for name in [gt["entity_name"], *gt["entity_aliases"]]
                ),
                "core_offerings": cache[k_off],
                "target_audience": cache[k_aud],
                "concrete_facts": tf >= 2,
            }
            rest = sum(fields[f] for f in ("entity_name", "core_offerings", "concrete_facts"))
            strict = fields["target_qualified"] and fields["sector"] and rest >= 2
            purpose = fields["sector"] and fields["core_offerings"] and fields["target_audience"]
            cond_grades[pid] = {
                **fields,
                "facts_recovered": round(rec, 3),
                "facts_true": tf,
                "field_accuracy": round(sum(fields.values()) / len(fields), 3),
                "strict": strict,
                "site_purpose_right": purpose,
            }
        out[cond] = cond_grades
        g = cond_grades.values()
        n = len(cond_grades)
        print(
            f"{cond:22s}: strict={sum(x['strict'] for x in g):2d}/{n} ({100*sum(x['strict'] for x in g)/n:5.1f}%)  "
            f"purpose={sum(x['site_purpose_right'] for x in g):2d}/{n}  "
            f"field_acc={sum(x['field_accuracy'] for x in g)/n:.3f}",
            flush=True,
        )

    (V2_DATA / "grades.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
