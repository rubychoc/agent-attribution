"""
redecide_seeded.py

Re-apply the keep/remove decision to every already-verified (document, semantic) pair
using the CURRENT signature policy, without asking the model anything again.

Why this exists: gemma's verdicts are cached by content hash, but the final decision
also depends on `semantic_validators.check_deterministic`. When that policy changes --
e.g. the four allowlist checks that used to return ABSENT on a non-match now return
UNCERTAIN -- every decision made under the old policy is stale. Shards already running
hold the old module in memory, so a uniform dataset can only come from one final pass
over all partials. That pass is CPU-only and takes minutes.

Pairs whose cached verdict cannot be located (documents long enough to have been split
into chunks, whose cache keys depend on the per-GPU token budget) are left exactly as
they were and reported, rather than guessed at.

Usage:
  python redecide_seeded.py --dry-run     # report what would change
  python redecide_seeded.py               # rewrite the partials in place
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_validators import check_deterministic  # noqa: E402
from semantics import load_semantics  # noqa: E402
import paths  # noqa: E402
from verify_labels import _decide, cache_key  # noqa: E402

BASE = paths.WEB_AGENTS_DIR
SRC_DIR = BASE / "datasets" / "modernBERT_testing_data_topical"
OUT_DIR = BASE / "datasets" / "modernBERT_testing_data_topical_verified"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(OUT_DIR / "_verify_work"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--explain", type=int, default=0, help="Print up to N examples per change category.")
    args = ap.parse_args()

    work = Path(args.work_dir)
    partial_dir = work / "partial"

    cache: dict = {}
    for cf in sorted(work.glob("verification_cache.*.json")):
        try:
            cache.update(json.loads(cf.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            print(f"  [warn] unreadable cache {cf.name}", file=sys.stderr)
    print(f"cached model verdicts: {len(cache)}")

    # Keyed by (stem, id), NOT id alone: 47 document ids appear in more than one
    # k-file with DIFFERENT injected html, so a flat id->html map silently returns
    # another file's version of the document and every cache lookup for it misses
    # or, worse, hits the wrong document's verdict.
    html: dict[tuple[str, str], str] = {}
    for src in sorted(SRC_DIR.glob("*_semantics.json")):
        if src.stem == "corpus_merged":
            continue
        for r in json.loads(src.read_text(encoding="utf-8")):
            html[(src.stem, r["id"])] = r.get("html") or ""

    sems = sorted(load_semantics())
    changed = Counter()
    examples = __import__('collections').defaultdict(list)
    unresolved = 0
    total = 0
    files_touched = 0

    for pf in sorted(partial_dir.glob("*.json")):
        stem = pf.name.split(".")[0]
        rows = json.loads(pf.read_text(encoding="utf-8"))
        dirty = False
        for row in rows:
            raw = html.get((stem, row["id"]), "")
            sig_memo = None
            kept: list[str] = []
            for s in row.get("semantics_original", []):
                d = row["decisions"].get(s)
                if d is None:
                    continue
                total += 1
                c = cache.get(cache_key(raw, s))
                if c is None:
                    unresolved += 1
                    if d["keep"]:
                        kept.append(s)
                    continue
                pooled = (c["present"], bool(c.get("quote_ok")), c.get("evidence", ""))
                if pooled[0] == 1 and pooled[1]:
                    sig_result = None
                else:
                    if sig_memo is None:
                        sig_memo = check_deterministic(raw, sems)
                    sig_result = sig_memo[s]
                nd = _decide(pooled, sig_result, 1)
                new = {"keep": nd["pred"], "source": nd["source"],
                       "confident": nd["confident"], "evidence": nd.get("evidence", "")}
                if new["keep"] != d["keep"]:
                    cat = f'{d["source"]}:{d["keep"]}->{new["source"]}:{new["keep"]}'
                    changed[cat] += 1
                    if args.explain and len(examples[cat]) < args.explain:
                        examples[cat].append({
                            "id": row["id"], "semantic": s,
                            "old": d, "new": new,
                            "cached_model": {k2: c[k2] for k2 in ("present", "quote_ok")},
                            "cached_evidence": (c.get("evidence") or "")[:120],
                            "sig": str(sig_result.verdict) if sig_result is not None else "not consulted",
                        })
                    dirty = True
                row["decisions"][s] = new
                if new["keep"]:
                    kept.append(s)
            if kept != row["semantics"]:
                row["semantics"] = kept
                dirty = True
        if dirty and not args.dry_run:
            shutil.copy2(pf, pf.with_suffix(".json.preredecide"))
            tmp = pf.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(pf)
            files_touched += 1

    print(f"decisions examined : {total}")
    print(f"unresolved (chunked docs, left untouched): {unresolved}")
    print(f"decisions CHANGED  : {sum(changed.values())}")
    for k, v in changed.most_common():
        print(f"   {k:<44} {v}")
    for cat, exs in examples.items():
        print(f"\n--- {cat}")
        for e in exs:
            print(f"   {e['id']} {e['semantic']}  cached_model={e['cached_model']}  sig={e['sig']}")
            print(f"      old={e['old']['source']}/keep={e['old']['keep']}  new={e['new']['source']}/keep={e['new']['keep']}")
            print(f"      evidence={e['cached_evidence']!r}")
    print("DRY RUN - nothing written" if args.dry_run else f"rewrote {files_touched} partial files (.preredecide backups kept)")


if __name__ == "__main__":
    main()
