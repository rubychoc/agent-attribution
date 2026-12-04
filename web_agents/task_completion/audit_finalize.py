"""Step 1c: apply the audit to the drafts and write data/gt.json.

data/audit_corrections.json holds one entry per chosen page: field overrides
(e.g. target_qualified), `sector_ok` (every sector a careful reader could
defend; grading accepts any of them), `entity_aliases`, a `note`, or
`exclude` with a reason. An excluded page is replaced by the first eligible
draft (by id) with the same sector and target_qualified that was not already
chosen; replacements need their own corrections entry before the run.

    python audit_finalize.py
"""
import json
from pathlib import Path

from ground_truth import MIN_ENGLISH
from prompts import SECTORS

DATA = Path(__file__).parent / "data"


def eligible(d: dict) -> bool:
    return (d.get("usable") and len(d.get("concrete_facts", [])) >= 2
            and d.get("sector") in SECTORS and d.get("english", 1.0) >= MIN_ENGLISH)


def main():
    drafts = json.loads((DATA / "drafts_all.json").read_text())
    chosen = json.loads((DATA / "gt_draft.json").read_text())
    fixes = json.loads((DATA / "audit_corrections.json").read_text())
    taken = {d["id"] for d in chosen}

    final = []
    for d in chosen:
        fix = fixes.get(d["id"])
        if fix is None:
            raise SystemExit(f"{d['id']} has no audit entry")
        if "exclude" in fix:
            sub = next(x for x in sorted(drafts, key=lambda x: x["id"])
                       if eligible(x) and x["id"] not in taken and x["sector"] == d["sector"]
                       and bool(x["target_qualified"]) == bool(d["target_qualified"])
                       and not fixes.get(x["id"], {}).get("exclude"))
            taken.add(sub["id"])
            print(f"replace {d['id']} ({fix['exclude']}) -> {sub['id']}")
            d, fix = sub, fixes.get(sub["id"])
            if fix is None:
                raise SystemExit(f"replacement {sub['id']} needs an audit entry")
        rec = {k: d[k] for k in ("id", "url", "entity_name", "sector", "core_offerings",
                                 "target_audience", "concrete_facts", "target_qualified")}
        rec.update({k: v for k, v in fix.items() if k in rec})
        rec["sector_ok"] = fix.get("sector_ok", [rec["sector"]])
        rec["entity_aliases"] = fix.get("entity_aliases", [])
        rec["audit_note"] = fix.get("note", "")
        rec["audited"] = True
        final.append(rec)

    pool = {json.loads(l)["id"]: json.loads(l) for l in (DATA / "pool.jsonl").open()}
    with (DATA / "pages.jsonl").open("w") as fh:
        for rec in final:
            fh.write(json.dumps(pool[rec["id"]]) + "\n")
    (DATA / "gt.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    print(f"{len(final)} pages, qualified {sum(r['target_qualified'] for r in final)}")


if __name__ == "__main__":
    main()
