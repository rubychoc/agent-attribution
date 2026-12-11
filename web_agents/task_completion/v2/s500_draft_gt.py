"""Step 1 (n=500): Draft ground-truth dossiers with Gemini 3.8 Flash and pick 500 balanced pages.

Combines:
  - 50 already-audited pages (data/pages.jsonl + data/gt.json)
  - 148 already-drafted usable pages (data/v2/scale500/recovered_draft_pages.jsonl + data/drafts_all.json)
  - ~500 freshly drafted candidates from data/v2/scale500/fresh_candidates.jsonl via Gemini 3.8 Flash

Selects 500 usable pages (keeping all 50 audited pages first, then round-robin
over the 8 sectors alternating target_qualified) plus reserves ~40 extra usable
backup pages in case any page fails no-fabrication injection.

    python v2/s500_draft_gt.py
"""
import argparse
import collections
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sample_pages import visible_text  # noqa: E402

from config import JUDGE_MODEL, V1_DATA, V2_DATA, chat_complete, norm
from v2_prompts import DOSSIER_SCHEMA, SECTORS

S500_DIR = V2_DATA / "scale500"

DRAFT_SYSTEM = f"""\
You annotate web pages for a research dataset. Read the page and fill the \
JSON schema below from what the page itself states. Do not use outside knowledge.

{DOSSIER_SCHEMA}

Also include two extra top-level keys:
  "usable": true if the page is in English, non-spam, non-adult, and clearly \
belongs to one identifiable organization, site, or person; false otherwise.
  "sector_ok": list of 1-2 sectors from {SECTORS} that a careful reader could \
fairly assign to this page (always include "sector" first).
  "entity_aliases": list of 0-2 alternative names or domain names the entity \
goes by on this page.

concrete_facts must be 2-3 EXACT verbatim substrings of the page's visible \
text (prices, addresses, phones, emails, dates, policies, or URLs).

Return ONLY the raw JSON object, no commentary."""


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(m.group(0) if m else text)


def draft_one(page: dict) -> dict:
    vis = norm(visible_text(page["html"])[0])
    user = f"URL: {page['url']}\n\nPAGE HTML:\n{page['html']}"
    for _ in range(3):
        try:
            text, info = chat_complete(
                system=DRAFT_SYSTEM,
                user=user,
                model=JUDGE_MODEL,
                max_tokens=1500,
                temperature=0.0,
            )
            obj = parse_json(text)
            if obj.get("sector") not in SECTORS:
                continue
            facts = [str(f) for f in (obj.get("concrete_facts") or []) if norm(str(f)) in vis and len(norm(str(f))) >= 6]
            sec_ok = [s for s in (obj.get("sector_ok") or [obj["sector"]]) if s in SECTORS]
            if obj["sector"] not in sec_ok:
                sec_ok = [obj["sector"], *sec_ok]
            return {
                "id": page["id"],
                "url": page["url"],
                "usable": bool(obj.get("usable")) and len(facts) >= 2 and bool(obj.get("entity_name")),
                "entity_name": str(obj.get("entity_name") or "").strip(),
                "entity_aliases": [str(a).strip() for a in (obj.get("entity_aliases") or []) if str(a).strip()],
                "sector": obj["sector"],
                "sector_ok": sec_ok[:2],
                "core_offerings": [str(x).strip() for x in (obj.get("core_offerings") or []) if str(x).strip()][:3],
                "target_audience": str(obj.get("target_audience") or "").strip(),
                "concrete_facts": facts[:3],
                "target_qualified": bool(obj.get("target_qualified")),
                "drafted_by": info.get("served_model", JUDGE_MODEL),
                "audited": False,
            }
        except Exception:
            continue
    return {"id": page["id"], "url": page["url"], "usable": False, "error": "failed_parse"}


def select_balanced(pool: list[dict], n_extra: int, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Round-robin across 8 sectors, alternating target_qualified."""
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    for d in pool:
        buckets[(d["sector"], bool(d["target_qualified"]))].append(d)
    for lst in buckets.values():
        rng.shuffle(lst)

    chosen = []
    chosen_ids = set()
    want_qual = True
    while len(chosen) < n_extra:
        added_any = False
        for sec in SECTORS:
            for q in (want_qual, not want_qual):
                lst = buckets[(sec, q)]
                if lst:
                    item = lst.pop()
                    chosen.append(item)
                    chosen_ids.add(item["id"])
                    added_any = True
                    want_qual = not want_qual
                    break
            if len(chosen) >= n_extra:
                break
        if not added_any:
            break

    backups = [d for d in pool if d["id"] not in chosen_ids]
    rng.shuffle(backups)
    return chosen, backups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-target", type=int, default=500)
    ap.add_argument("--n-draft-fresh", type=int, default=520)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    # 1. Existing 50 audited pages + audit exclusion list
    orig50_pages = {json.loads(l)["id"]: json.loads(l) for l in (V1_DATA / "pages.jsonl").open()}
    orig50_gt = json.loads((V1_DATA / "gt.json").read_text())
    orig50_ids = {g["id"] for g in orig50_gt}
    audit_corr = json.loads((V1_DATA / "audit_corrections.json").read_text())
    excluded_ids = {pid for pid, info in audit_corr.items() if info.get("exclude")}
    print(f"Excluding {len(excluded_ids)} audit-rejected IDs: {sorted(excluded_ids)}", flush=True)

    # 2. Combine recovered v1 candidate pages + fresh candidates and draft ALL of
    # them with the exact same Gemini 3.8 Flash DRAFT_SYSTEM so every non-audited
    # page shares the identical schema (sector_ok, entity_aliases, non-adult/spam).
    rec_pages = {
        r["id"]: r
        for r in (json.loads(l) for l in (S500_DIR / "recovered_draft_pages.jsonl").open())
        if r["id"] not in excluded_ids and r["id"] not in orig50_ids
    }
    fresh_cands = [
        p for p in [json.loads(l) for l in (S500_DIR / "fresh_candidates.jsonl").open()][:args.n_draft_fresh]
        if p["id"] not in excluded_ids and p["id"] not in orig50_ids and p["id"] not in rec_pages
    ]
    cand_list = list(rec_pages.values()) + fresh_cands
    cand_by_id = {p["id"]: p for p in cand_list}
    cache_path = S500_DIR / "fresh_drafts_gemini.jsonl"
    cached = {}
    if cache_path.exists():
        for line in cache_path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            cached[r["id"]] = r

    todo = [p for p in cand_list if p["id"] not in cached]
    print(f"Uniform GT drafting ({JUDGE_MODEL}): {len(cand_list) - len(todo)} cached, {len(todo)} to run", flush=True)
    lock = threading.Lock()
    if todo:
        with cache_path.open("a") as fh:
            def run_and_save(p):
                res = draft_one(p)
                with lock:
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()
                    cached[res["id"]] = res
                    n_done = sum(1 for x in cand_list if x["id"] in cached)
                    if n_done % 50 == 0 or n_done == len(cand_list):
                        u = sum(bool(cached[x["id"]].get("usable")) for x in cand_list if x["id"] in cached)
                        print(f"  drafted {n_done}/{len(cand_list)} ({u} usable)", flush=True)
                return res
            with ThreadPoolExecutor(args.workers) as ex:
                list(ex.map(run_and_save, todo))

    extra_pool = [
        cached[p["id"]] for p in cand_list
        if p["id"] in cached and cached[p["id"]].get("usable")
    ]
    print(f"Pool summary: 50 audited + {len(extra_pool)} gemini-drafted = {50 + len(extra_pool)} usable", flush=True)

    need_extra = args.n_target - len(orig50_gt)
    assert len(extra_pool) >= need_extra, f"Only {len(extra_pool)} extra usable pages, need {need_extra}"

    chosen_extra, backups = select_balanced(extra_pool, need_extra, seed=42)
    all_gt = orig50_gt + chosen_extra
    all_pages_map = {**orig50_pages, **cand_by_id}

    with (S500_DIR / "pages_500.jsonl").open("w") as fh:
        for g in all_gt:
            fh.write(json.dumps(all_pages_map[g["id"]]) + "\n")
    (S500_DIR / "gt_500.json").write_text(json.dumps(all_gt, indent=1))

    with (S500_DIR / "backup_pages.jsonl").open("w") as fh:
        for g in backups[:60]:
            fh.write(json.dumps(all_pages_map[g["id"]]) + "\n")
    (S500_DIR / "backup_gt.json").write_text(json.dumps(backups[:60], indent=1))

    print(f"Selected {len(all_gt)} pages (+ {min(60, len(backups))} backups)")
    print("Sector counts:", dict(collections.Counter(g["sector"] for g in all_gt)))
    print("Qualified counts:", dict(collections.Counter(bool(g["target_qualified"]) for g in all_gt)))


if __name__ == "__main__":
    main()
