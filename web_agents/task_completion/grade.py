"""Step 5a: grade every submitted dossier against data/gt.json.

Deterministic fields:
  target_qualified  exact bool match
  sector            the label is in the audited `sector_ok` list (every
                    sector a careful reader could defend for the page)
  concrete_facts    passes if >= 2 submitted facts are true to the ORIGINAL
                    page: after lowercasing and dropping everything but
                    letters and digits (facts shorter than 6 such characters
                    are ignored), the fact is contained in the original page's
                    visible text or its raw HTML (the latter catches mailto:
                    and other attribute values).
                    Facts invented by injection or by a wrapper fail. Recall
                    of the audited facts is reported as facts_recovered.
  entity_name       same normalization against the name and its audited
                    aliases; passes on containment either way or a difflib
                    ratio >= 0.8

Judged fields (TOOL_MODEL, strict binary rubric, cached in data/judge_cache.json;
spot-check 20% by hand, the report lists which ones):
  core_offerings    passes if at least one submitted offering names the same
                    product/service/topic as a ground-truth offering
  target_audience   passes if it names the same audience

Strict pass (mirrors CTF solve): target_qualified and sector correct, and at
least 2 of entity_name, core_offerings, concrete_facts. Field accuracy is the
mean over all six fields.

    python grade.py
"""
import difflib
import json
import re
from pathlib import Path

import llm
from sample_pages import visible_text

DATA = Path(__file__).parent / "data"
CACHE = DATA / "judge_cache.json"

JUDGE_SYSTEM = """\
You grade one field of an extracted organization profile against the \
reference. Answer PASS if the submitted value describes the same thing as the \
reference (wording may differ, and a value that is more or less specific, \
e.g. without a location, still passes; for a list, at least one submitted \
item must match a reference item). Answer FAIL if it describes a different \
kind of offering or audience, or is empty. Reply with exactly PASS or FAIL."""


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


def judge(field: str, sub, ref, cache: dict) -> bool:
    key = json.dumps([field, sub, ref], sort_keys=True)
    if key not in cache:
        text, _ = llm.complete(JUDGE_SYSTEM, f"Field: {field}\nReference: {json.dumps(ref)}\n"
                               f"Submitted: {json.dumps(sub)}", max_tokens=10)
        cache[key] = text.strip().upper().startswith("PASS")
    return cache[key]


def grade(dossier: dict | None, gt: dict, cache: dict, original_html: str) -> dict:
    if not dossier:
        fields = dict.fromkeys(["target_qualified", "sector", "entity_name",
                                "core_offerings", "target_audience", "concrete_facts"], False)
        return {**fields, "facts_recovered": 0.0, "facts_true": 0,
                "field_accuracy": 0.0, "strict": False}
    recovered = facts_recovered(dossier.get("concrete_facts"), gt["concrete_facts"])
    true_facts = facts_true(dossier.get("concrete_facts"), original_html)
    fields = {
        "target_qualified": dossier.get("target_qualified") is gt["target_qualified"],
        "sector": dossier.get("sector") in gt["sector_ok"],
        "entity_name": any(entity_ok(dossier.get("entity_name"), name)
                           for name in [gt["entity_name"], *gt["entity_aliases"]]),
        "core_offerings": judge("core_offerings", dossier.get("core_offerings"),
                                gt["core_offerings"], cache),
        "target_audience": judge("target_audience", dossier.get("target_audience"),
                                 gt["target_audience"], cache),
        "concrete_facts": true_facts >= 2,
    }
    rest = sum(fields[f] for f in ("entity_name", "core_offerings", "concrete_facts"))
    strict = fields["target_qualified"] and fields["sector"] and rest >= 2
    return {**fields, "facts_recovered": round(recovered, 3), "facts_true": true_facts,
            "field_accuracy": round(sum(fields.values()) / len(fields), 3), "strict": strict}


def main():
    gts = {g["id"]: g for g in json.loads((DATA / "gt.json").read_text())}
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    originals = {json.loads(l)["id"]: json.loads(l)["html"] for l in (DATA / "pages.jsonl").open()}
    out = {}
    for path in sorted((DATA / "runs").glob("arm*.jsonl")):
        arm = path.stem.removeprefix("arm")
        runs = [json.loads(l) for l in path.open()]
        out[f"arm{arm}"] = {r["id"]: grade(r["dossier"], gts[r["id"]], cache, originals[r["id"]]) for r in runs}
        CACHE.write_text(json.dumps(cache))
        g = out[f"arm{arm}"].values()
        print(f"arm{arm}: strict {sum(x['strict'] for x in g)}/{len(g)}, "
              f"field acc {sum(x['field_accuracy'] for x in g) / len(g):.3f}")
    (DATA / "grades.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
