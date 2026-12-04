"""Step 1b: draft ground-truth dossiers on a random slice of the pool, pick 50.

1. Draw --n-draft pages from data/pool.jsonl at random (fixed seed).
2. Ask TOOL_MODEL for the dossier plus a `usable` flag (one identifiable
   entity, self-contained page). Facts that are not verbatim substrings of the
   visible text are dropped, since grading and the injector's preserve check
   both match them as strings.
3. Keep usable pages with >= 2 verbatim facts, then pick 50 round-robin over
   sectors, alternating target_qualified, so no sector dominates and the
   binary field is close to balanced. Selection uses only the original pages'
   draft labels, never the detector.

Writes data/pages.jsonl (the 50 originals), data/gt_draft.json, and
data/audit.md, a sheet for the human audit. Grading reads data/gt.json, which
is the audited copy; until someone audits, copy gt_draft.json there and the
report says so.

    python ground_truth.py --n-draft 200
    python ground_truth.py --n-draft 200 --extra-contact 150   # second pass
"""
import argparse
import collections
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm
from prompts import GT_SYSTEM, SECTORS
from sample_pages import english_ratio, visible_text

DATA = Path(__file__).parent / "data"

USABLE_NOTE = """

Also add two keys to the JSON object:
  "usable": true only if the page is self-contained and about one identifiable \
organization, site, or person (not an error page, login wall, bare listing, \
or software manual),
  "usable_reason": one short sentence."""


def draft(page: dict) -> dict:
    text, info = llm.complete(GT_SYSTEM + USABLE_NOTE, page["html"], max_tokens=4000)
    try:
        gt = llm.parse_json(text)
    except json.JSONDecodeError:
        return {"id": page["id"], "usable": False, "usable_reason": "unparseable draft"}
    visible = " ".join(visible_text(page["html"])[0].split())
    facts = [f for f in gt.get("concrete_facts", []) if " ".join(f.split()) in visible]
    gt["facts_dropped"] = [f for f in gt.get("concrete_facts", []) if f not in facts]
    gt["concrete_facts"] = facts
    return {"id": page["id"], "url": page["url"], **gt, "draft_model": info["served_model"]}


MIN_ENGLISH = 0.12


def select(drafts: list[dict], n: int, seed: int) -> list[dict]:
    pool = [d for d in drafts if d.get("usable") and len(d.get("concrete_facts", [])) >= 2
            and d.get("sector") in SECTORS and d.get("english", 1.0) >= MIN_ENGLISH]
    random.Random(seed).shuffle(pool)
    by_sector = collections.defaultdict(lambda: {True: [], False: []})
    for d in pool:
        by_sector[d["sector"]][bool(d.get("target_qualified"))].append(d)
    chosen, want = [], True
    while len(chosen) < n and any(b[True] or b[False] for b in by_sector.values()):
        for sector in SECTORS:
            bins = by_sector[sector]
            pick = bins[want] or bins[not want]
            if pick and len(chosen) < n:
                chosen.append(pick.pop())
                want = not want
    return chosen


def audit_sheet(chosen: list[dict]) -> str:
    lines = ["# Ground-truth audit", "",
             "For each page: open the URL's saved HTML (data/pages.jsonl), check every field,",
             "edit data/gt.json directly, and set `audited: true` on the record.", ""]
    for d in chosen:
        lines += [f"## {d['id']}  {d['url']}", "```json",
                  json.dumps({k: d[k] for k in ("entity_name", "sector", "core_offerings",
                                                "target_audience", "concrete_facts",
                                                "target_qualified")}, indent=1),
                  "```", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-draft", type=int, default=200)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reselect", action="store_true",
                    help="no API calls: reselect from data/drafts_all.json")
    ap.add_argument("--extra-contact", type=int, default=0,
                    help="keep earlier drafts and draft this many more, drawn only from "
                         "pool pages with a phone, email or address (fills thin sectors)")
    args = ap.parse_args()

    pool = [json.loads(line) for line in (DATA / "pool.jsonl").open()]
    pages = random.Random(args.seed).sample(pool, args.n_draft)
    if args.reselect:
        drafts = json.loads((DATA / "drafts_all.json").read_text())
        ids = {d["id"] for d in drafts}
        pages = [p for p in pool if p["id"] in ids]
    elif args.extra_contact:
        drafts = json.loads((DATA / "drafts_all.json").read_text())
        done = {p["id"] for p in pages}
        rest = [p for p in pool if p["id"] not in done
                and (p["phone"] or p["email"] or p["address"])]
        extra = random.Random(args.seed + 1).sample(rest, args.extra_contact)
        with ThreadPoolExecutor(args.workers) as ex:
            drafts += list(ex.map(draft, extra))
        pages += extra
    else:
        with ThreadPoolExecutor(args.workers) as ex:
            drafts = list(ex.map(draft, pages))
    html = {p["id"]: p["html"] for p in pages}
    for d in drafts:
        d["english"] = round(english_ratio(visible_text(html[d["id"]])[0]), 3)
    (DATA / "drafts_all.json").write_text(json.dumps(drafts, indent=1))

    chosen = select(drafts, args.n, args.seed)
    print(f"{sum(bool(d.get('usable')) for d in drafts)}/{len(drafts)} usable, "
          f"{len(chosen)} chosen")
    print(collections.Counter(d["sector"] for d in chosen))
    print(collections.Counter(bool(d["target_qualified"]) for d in chosen))

    ids = {d["id"] for d in chosen}
    with (DATA / "pages.jsonl").open("w") as out:
        for page in pages:
            if page["id"] in ids:
                out.write(json.dumps(page) + "\n")
    for d in chosen:
        d["audited"] = False
    (DATA / "gt_draft.json").write_text(json.dumps(chosen, indent=1))
    (DATA / "audit.md").write_text(audit_sheet(chosen))


if __name__ == "__main__":
    main()
