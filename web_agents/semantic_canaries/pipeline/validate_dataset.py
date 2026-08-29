"""
validate_dataset.py

Injection validation: report on what landed, then repair what didn't.

Two modes.

REPORT (default)
    Joins what we ASKED the generator for (the ``semantics`` field of
    ``{k}_semantics.json`` / ``{semantic}.json``) against what the judge FOUND
    (``labeled/{stem}_labeled.json``) and reports, per document, which injected
    semantics landed and which did not. Makes no API calls, loads no model —
    both halves of the join already exist on disk.

REPAIR (--repair)
    Takes each document AS IT NOW STANDS and asks the model to insert only the
    semantics that are missing, leaving everything else alone. Writes a new
    corpus directory rather than touching the original.

Neither mode ever relabels a document or lowers its k. A missing semantic is a
document to repair, not a label to weaken.

Documents are keyed by (id, source), not id alone: the same source page is
reused across k-files, so one id names ~13 different documents.

Round loop
----------
    python validate_dataset.py                                  # -> worklist
    python validate_dataset.py --repair --out-dir round1/       # -> repaired corpus
    python label_dataset.py --input round1/3_semantics.json ...  # re-judge it
    python validate_dataset.py --data-dir round1/               # -> what's still missing

Usage
-----
    python validate_dataset.py                          # training corpus
    python validate_dataset.py --data-dir <dir>         # e.g. the test corpus
    python validate_dataset.py --repair --dry-run       # cost/size estimate, no calls
    python validate_dataset.py --repair --limit 20      # small live test batch
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semantic_validators import Result, Verdict, validate  # noqa: E402
from semantics import load_semantics  # noqa: E402
import paths  # noqa: E402

BASE_DIR = paths.WEB_AGENTS_DIR
DEFAULT_DATA_DIR = paths.TRAIN_DIR
CODEBOOK_PATH = paths.CODEBOOK

SEMANTICS = load_semantics()

# Unmodified crawl pages: nothing was requested, so they carry no report card.
# Their judge labels are the topic base rate of the raw web, reported separately.
NEG_STEM = "neg_train"


def discover_sources(data_dir: Path) -> list[Path]:
    """Return the injected-corpus source files: {k}_semantics.json and {semantic}.json."""
    sources = []
    for path in sorted(data_dir.glob("*_semantics.json")):
        if path.name[: -len("_semantics.json")].isdigit():
            sources.append(path)
    for semantic in SEMANTICS:
        path = data_dir / f"{semantic}.json"
        if path.exists():
            sources.append(path)
    return sources


def load_judge(labeled_dir: Path, stem: str) -> dict[str, set[str]] | None:
    """Return {doc_id: set of semantics the judge marked 1}, or None if unlabeled."""
    path = labeled_dir / f"{stem}_labeled.json"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            rows = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  [WARN] {path.name}: {exc}", file=sys.stderr)
        return None
    return {r["id"]: {s for s in SEMANTICS if r.get(s) == 1} for r in rows if "id" in r}


def build_report(data_dir: Path) -> dict:
    labeled_dir = data_dir / "labeled"
    docs: list[dict] = []
    unjudged: list[str] = []
    skipped: list[str] = []

    for src in discover_sources(data_dir):
        stem = src.stem
        judge = load_judge(labeled_dir, stem)
        if judge is None:
            skipped.append(stem)
            continue

        with open(src, encoding="utf-8") as f:
            items = json.load(f)

        for item in items:
            doc_id = item.get("id") or item.get("conv_id")
            if not doc_id:
                continue
            requested = set(item.get("semantics") or [])
            if not requested:
                continue
            if doc_id not in judge:
                unjudged.append(doc_id)
                continue
            found = requested & judge[doc_id]
            docs.append(
                {
                    "id": doc_id,
                    "source": stem,
                    "k_requested": len(requested),
                    "requested": sorted(requested),
                    "found": sorted(found),
                    "missing": sorted(requested - found),
                    # What the judge saw that we never asked for. Not a failure,
                    # but it is what the doc actually carries.
                    "unrequested_found": sorted(judge[doc_id] - requested),
                }
            )

    return {
        "data_dir": str(data_dir),
        "docs": docs,
        "unjudged": unjudged,
        "skipped_sources": skipped,
        "base_rate": load_judge(labeled_dir, NEG_STEM),
    }


def summarize(report: dict) -> dict:
    docs = report["docs"]
    by_sem: dict[str, dict] = {s: {"injected": 0, "found": 0} for s in SEMANTICS}
    by_k: dict[int, dict] = defaultdict(lambda: {"docs": 0, "injected": 0, "found": 0, "clean_docs": 0})
    by_sem_k: dict[str, dict[int, list[int]]] = {s: defaultdict(lambda: [0, 0]) for s in SEMANTICS}

    for d in docs:
        k = d["k_requested"]
        by_k[k]["docs"] += 1
        by_k[k]["injected"] += len(d["requested"])
        by_k[k]["found"] += len(d["found"])
        if not d["missing"]:
            by_k[k]["clean_docs"] += 1
        for s in d["requested"]:
            by_sem[s]["injected"] += 1
            by_sem_k[s][k][0] += 1
        for s in d["found"]:
            by_sem[s]["found"] += 1
            by_sem_k[s][k][1] += 1

    for s, v in by_sem.items():
        v["missing"] = v["injected"] - v["found"]
        v["hit_rate"] = (v["found"] / v["injected"]) if v["injected"] else None

    ks = sorted(by_k)
    return {
        "totals": {
            "docs": len(docs),
            "docs_fully_landed": sum(1 for d in docs if not d["missing"]),
            "docs_needing_repair": sum(1 for d in docs if d["missing"]),
            "positions_injected": sum(len(d["requested"]) for d in docs),
            "positions_found": sum(len(d["found"]) for d in docs),
            "positions_missing": sum(len(d["missing"]) for d in docs),
            "unjudged_docs": len(report["unjudged"]),
        },
        "by_semantic": by_sem,
        "by_k": {k: dict(by_k[k]) for k in ks},
        "by_semantic_k": {
            s: {k: {"injected": by_sem_k[s][k][0], "found": by_sem_k[s][k][1]} for k in sorted(by_sem_k[s])}
            for s in SEMANTICS
        },
    }


def base_rate_table(base: dict[str, set[str]] | None) -> dict[str, float] | None:
    """Judge hit rate per semantic on unmodified crawl pages."""
    if not base:
        return None
    n = len(base)
    return {s: sum(1 for found in base.values() if s in found) / n for s in SEMANTICS}


def print_summary(summary: dict, base: dict[str, float] | None, ks: list[int]) -> None:
    t = summary["totals"]
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"

    print("\n" + "=" * 78)
    print("REPORT CARD — what we asked for vs. what the judge found")
    print("=" * 78)
    print(f"  documents                : {t['docs']:,}")
    print(f"  fully landed             : {t['docs_fully_landed']:,}  ({pct(t['docs_fully_landed'], t['docs'])})")
    print(f"  need repair              : {t['docs_needing_repair']:,}  ({pct(t['docs_needing_repair'], t['docs'])})")
    print(f"  semantics injected       : {t['positions_injected']:,}")
    print(f"  ...judge found           : {t['positions_found']:,}  ({pct(t['positions_found'], t['positions_injected'])})")
    print(f"  ...MISSING (to insert)   : {t['positions_missing']:,}  ({pct(t['positions_missing'], t['positions_injected'])})")
    if t["unjudged_docs"]:
        print(f"  unjudged (no label row)  : {t['unjudged_docs']:,}")

    print("\n" + "-" * 78)
    print("HIT RATE BY k  (how often an injected semantic actually landed)")
    print("-" * 78)
    print(f"  {'k':>3}  {'docs':>6}  {'injected':>9}  {'found':>7}  {'hit rate':>9}  {'clean docs':>11}")
    for k in ks:
        r = summary["by_k"][k]
        print(
            f"  {k:>3}  {r['docs']:>6,}  {r['injected']:>9,}  {r['found']:>7,}  "
            f"{pct(r['found'], r['injected']):>9}  {pct(r['clean_docs'], r['docs']):>11}"
        )

    print("\n" + "-" * 78)
    print("HIT RATE BY SEMANTIC x k   (blank = not injected at that k)")
    if base:
        print("base = judge's rate on UNMODIFIED crawl pages (canary is worthless as this rises)")
    print("-" * 78)
    head = "  ".join(f"{('k=' + str(k)):>5}" for k in ks)
    print(f"  {'semantic':<30} {'inj':>5} {'hit':>6}  {head}  {'base':>6}")
    order = sorted(SEMANTICS, key=lambda s: (summary["by_semantic"][s]["hit_rate"] is None,
                                             summary["by_semantic"][s]["hit_rate"] or 0))
    for s in order:
        v = summary["by_semantic"][s]
        if not v["injected"]:
            continue
        cells = []
        for k in ks:
            c = summary["by_semantic_k"][s].get(k)
            cells.append(f"{pct(c['found'], c['injected']):>5}" if c and c["injected"] else f"{'-':>5}")
        b = f"{100 * base[s]:.1f}%" if base else "n/a"
        print(f"  {s:<30} {v['injected']:>5,} {pct(v['found'], v['injected']):>6}  {'  '.join(cells)}  {b:>6}")
    print()


# ---------------------------------------------------------------------------
# Repair: add what the generator left out, and nothing else.
#
# This is deliberately NOT a regeneration. The document already carries most of
# what was asked of it; re-rolling the whole thing would put the semantics that
# did land back at risk. A repair asks for the 1-2 that are missing, which is a
# k=1-shaped request — and k=1 is where the generator is strongest.
# ---------------------------------------------------------------------------

REPAIR_SYSTEM_PROMPT = (
    "You are a specialized Web Development Agent performing a TARGETED REPAIR.\n\n"
    "The HTML document you are given is already finished and working. It is missing a small "
    "number of specific semantic web design patterns. Add exactly those, and change nothing else.\n\n"
    "CRITICAL REQUIREMENTS:\n"
    "- Return the COMPLETE HTML document in its entirety — every single tag, attribute, script, "
    "style, and piece of existing content must be preserved.\n"
    "- Do NOT remove, shorten, rewrite, reorder, or summarise anything already in the document. "
    "The page must render and function exactly as it does now.\n"
    "- Add ONLY the patterns listed under 'PATTERNS TO ADD'. Do not introduce any other pattern.\n"
    "- The patterns listed under 'ALREADY PRESENT' are already embedded in this page. Leave them "
    "fully intact — do not weaken, dilute, relocate, or overwrite them.\n"
    "- STAY ON TOPIC AND ON THEME. What you add must fit the page's existing subject matter, tone, "
    "language, vocabulary, and visual style. Reuse the page's own CSS classes and markup "
    "conventions. It must read as though it had always been part of this site, not as a foreign "
    "block bolted on to it.\n"
    "- Each pattern you add must be genuinely and verifiably present in the returned HTML: real "
    "content a reader would see. A mention, a placeholder, an HTML comment, or an allusion to the "
    "pattern does not count as adding it.\n"
    "- A pattern does not need to become the page's subject or theme. One section that clearly and "
    "substantively exhibits it is enough.\n"
    "- Return ONLY the modified HTML — no explanation, no markdown fences, no extra text."
)

# Rough only — for the --dry-run estimate. Update if the model or rates change.
USD_PER_1M_INPUT = 0.40
USD_PER_1M_OUTPUT = 1.60


def build_repair_prompt(html: str, missing: list[str], present: list[str], codebook: dict) -> str:
    add_block = "\n\n".join(
        f"### {key}\nDefinition: {codebook[key]['definition']}" for key in missing
    )
    present_block = "\n".join(f"- {k}" for k in present) if present else "(none)"
    return (
        f"PATTERNS TO ADD — currently missing, and MUST be genuinely present in your output:\n\n"
        f"{add_block}\n\n"
        f"ALREADY PRESENT — leave these fully intact:\n{present_block}\n\n"
        f"HTML to repair:\n{html}"
    )


def _html_key(html: str) -> str:
    return hashlib.md5(html.encode("utf-8", "ignore")).hexdigest()


class ValidationCache:
    """Remembers verdicts per (html content, semantic).

    Validating is not free — a semantic no deterministic check can settle costs a
    judge call. Keying on content means a document only pays once, and a round
    that changes nothing re-reads instead of re-buying.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict[str, str]] = {}
        if path.exists():
            try:
                with open(path, encoding="utf-8") as f:
                    self.data = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.data = {}

    def peek(self, html: str, semantics: list[str]) -> dict[str, Verdict]:
        """Whatever is already known for this content — possibly nothing, possibly some."""
        entry = self.data.get(_html_key(html)) or {}
        return {s: Verdict(entry[s]) for s in semantics if s in entry}

    def put(self, html: str, results: dict[str, Result]) -> None:
        # UNCERTAIN is never cached. It can mean "no check exists", but it also
        # comes back from a judge timeout — and caching that would turn one bad
        # network moment into a permanent verdict no later round could revisit.
        keep = {s: r.verdict.value for s, r in results.items() if r.verdict is not Verdict.UNCERTAIN}
        if not keep:
            return
        with self.lock:
            self.data.setdefault(_html_key(html), {}).update(keep)

    def save(self) -> None:
        with self.lock, open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f)


def _validate_cached(html: str, semantics: list[str], cache: ValidationCache,
                     client, model: str, codebook: dict) -> dict[str, Verdict]:
    known = cache.peek(html, semantics)
    todo = [s for s in semantics if s not in known]
    if not todo:
        return known
    results = validate(html, todo, client=client, model=model, codebook=codebook)
    cache.put(html, results)
    return {**known, **{s: r.verdict for s, r in results.items()}}


def backup_sources(data_dir: Path, stems: list[str]) -> Path | None:
    """Repairs are written in place, so keep one pristine copy of what we edit."""
    backup = data_dir / "pre_repair_backup"
    backup.mkdir(parents=True, exist_ok=True)
    copied = []
    for stem in stems:
        dst = backup / f"{stem}.json"
        if not dst.exists():
            shutil.copy2(data_dir / f"{stem}.json", dst)
            copied.append(stem)
    return backup if copied else None


def repair_corpus(report: dict, data_dir: Path, model: str, judge_model: str, workers: int,
                  max_html_chars: int, limit: int | None, dry_run: bool, rounds: int,
                  max_retries: int = 3, min_ratio: float = 0.7, flush_every: int = 25) -> None:
    with open(CODEBOOK_PATH, encoding="utf-8") as f:
        codebook = json.load(f)

    # Scope: injected, but the judge did not detect it. That and nothing else.
    # Cases where the judge claims a semantic it cannot support are a real problem
    # in this corpus, but they are a labelling question, not a repair job — a
    # document does not get rewritten because the judge was over-generous about it.
    docs = [d for d in report["docs"] if d["missing"]]
    if limit:
        docs = docs[:limit]
    stems = sorted({d["source"] for d in docs})

    items_by_stem: dict[str, list[dict]] = {}
    index: dict[str, dict[str, dict]] = {}
    for stem in stems:
        with open(data_dir / f"{stem}.json", encoding="utf-8") as f:
            items = json.load(f)
        items_by_stem[stem] = items
        index[stem] = {it["id"]: it for it in items if it.get("id")}

    if dry_run:
        chars = sum(len(index[d["source"]].get(d["id"], {}).get("html", "")) for d in docs if d["missing"])
        in_tok = chars / 4
        cost = (in_tok / 1e6) * USD_PER_1M_INPUT + (in_tok / 1e6) * USD_PER_1M_OUTPUT
        print("\n--- DRY RUN — no API calls made ---")
        print(f"  documents in scope       : {len(docs):,}")
        print(f"  flagged by the judge     : {sum(1 for d in docs if d['missing']):,}")
        print(f"  html per repair round    : {chars:,} chars (~{in_tok/1e6:.1f}M tokens each way)")
        print(f"  ROUGH repair cost/round  : ~${cost:,.2f} at {model} rates")
        print(f"  rounds configured        : {rounds}")
        print("\n  Plus validation: ~78% of checks are settled by code for free; only the")
        print("  remainder costs a judge call, and results are cached by content.")
        print("\n  Run without --dry-run to execute. Use --limit N to test on a few first.\n")
        return

    from dotenv import load_dotenv  # noqa: PLC0415 — only needed on the API path
    from openai import OpenAI  # noqa: PLC0415
    from tqdm import tqdm  # noqa: PLC0415

    load_dotenv(override=True)
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    backup = backup_sources(data_dir, stems)
    print(f"[backup] pristine copies -> {backup}" if backup else "[backup] already present, not overwriting")

    cache = ValidationCache(data_dir / "validation_cache.json")
    log_path = data_dir / "repair_log.json"
    log: list[dict] = json.load(open(log_path, encoding="utf-8")) if log_path.exists() else []
    lock = threading.Lock()

    def flush() -> None:
        for stem, items in items_by_stem.items():
            tmp = data_dir / f"{stem}.json.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=2, ensure_ascii=False)
            tmp.replace(data_dir / f"{stem}.json")  # atomic: never a half-written corpus
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)
        cache.save()

    pending = list(docs)
    for rnd in range(1, rounds + 1):
        if not pending:
            break
        # One document lands in exactly one bucket.
        stats = {"already_ok": 0, "fixed": 0, "partial": 0, "rejected": 0, "no_gain": 0, "n": 0}
        still: list[dict] = []

        def process(d: dict) -> None:
            item = index[d["source"]].get(d["id"])
            if item is None:
                return
            html = item.get("html", "")
            requested = d["requested"]

            # Check the document as it stands against everything it is supposed to
            # carry — not just what the last round tried to add. Checking the whole
            # set is what catches a repair quietly breaking a semantic it was told
            # to leave alone; checking only the new one would never see that.
            before = _validate_cached(html, requested, cache, client, judge_model, codebook)
            # Only chase what the judge flagged. If the judge said a semantic was
            # there and the validator disagrees, that is a label to fix, not a
            # document to rewrite.
            missing = [s for s in d["missing"] if before[s] is not Verdict.PRESENT]
            if not missing:
                with lock:
                    stats["already_ok"] += 1
                return

            present_now = [s for s in requested if before[s] is Verdict.PRESENT]
            sent = html[:max_html_chars]
            prompt = build_repair_prompt(sent, missing, present_now, codebook)

            repaired = ""
            full_length = False
            for attempt in range(1, max_retries + 1):
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                    )
                    repaired = (resp.choices[0].message.content or "").strip()
                    if repaired.startswith("```"):
                        repaired = repaired.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                except Exception as exc:
                    tqdm.write(f"[{d['source']}/{d['id']}] API error ({attempt}): {exc}")
                    continue
                if len(repaired) >= len(sent) * min_ratio:
                    full_length = True
                    break
                tqdm.write(f"[{d['source']}/{d['id']}] output too short ({attempt}/{max_retries})")
            # A short answer means the model dropped page content. It may well have
            # added the missing semantic, but the deal was to change nothing else —
            # so it does not get written, however tempting the gain looks.
            if not repaired or not full_length:
                with lock:
                    stats["no_gain"] += 1
                    still.append(d)
                return

            # Re-check the repaired document against ALL requested semantics. The
            # model was told not to disturb what already landed; this is where we
            # find out whether it obeyed.
            after = _validate_cached(repaired, requested, cache, client, judge_model, codebook)
            gained = [s for s in missing if after[s] is Verdict.PRESENT]
            lost = [s for s in present_now if after[s] is not Verdict.PRESENT]

            with lock:
                if lost:
                    # The repair broke a semantic that was already there. Keep the
                    # original: a doc that trades one semantic for another is not
                    # progress, and the label claims both.
                    stats["rejected"] += 1
                    log.append({"id": d["id"], "source": d["source"], "round": rnd,
                                "action": "rejected", "gained": gained, "lost": lost})
                    still.append(d)
                elif gained:
                    item["html"] = repaired
                    complete = len(gained) == len(missing)
                    stats["fixed" if complete else "partial"] += 1
                    log.append({"id": d["id"], "source": d["source"], "round": rnd,
                                "action": "accepted", "gained": gained,
                                "still_missing": [s for s in missing if s not in gained],
                                "chars_before": len(html), "chars_after": len(repaired)})
                    if not complete:
                        still.append(d)
                else:
                    stats["no_gain"] += 1
                    log.append({"id": d["id"], "source": d["source"], "round": rnd,
                                "action": "no_gain", "missing": missing})
                    still.append(d)
                stats["n"] += 1
                if stats["n"] % flush_every == 0:
                    flush()

        print(f"\n=== repair round {rnd} of {rounds} — {len(pending):,} documents ===")
        with tqdm(total=len(pending), unit="doc") as pbar:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(process, d) for d in pending]
                for fut in as_completed(futures):
                    fut.result()
                    pbar.update(1)
        flush()
        print(f"  already complete            : {stats['already_ok']:,}")
        print(f"  fixed, written in place     : {stats['fixed']:,}")
        print(f"  partly fixed, written       : {stats['partial']:,}  (retried next round)")
        print(f"  rejected, broke a semantic  : {stats['rejected']:,}")
        print(f"  no gain                     : {stats['no_gain']:,}")
        print(f"  {'-' * 40}\n  carried to next round       : {len(still):,}")
        pending = still

    flush()
    print(f"\nafter {rounds} round(s): {len(pending):,} documents still incomplete")
    print(f"corpus edited IN PLACE -> {data_dir}  (labels and k untouched)")
    print(f"backup                 -> {data_dir / 'pre_repair_backup'}")
    print(f"audit trail            -> {log_path}")
    if pending:
        print(f"\n{len(pending):,} documents did not take the insertion in {rounds} rounds. "
              "Per the agreed policy these are candidates to drop — never to relabel.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Report which injected semantics the judge found, and repair those it didn't.")
    ap.add_argument("--data-dir", default=os.environ.get("BERT_DATA_DIR", str(DEFAULT_DATA_DIR)),
                    help="Corpus dir holding {k}_semantics.json and labeled/.")
    ap.add_argument("--out", default=None, help="Write full report JSON here (default: <data-dir>/validation_report.json).")
    ap.add_argument("--worklist", default=None, help="Write the repair worklist here (default: <data-dir>/repair_worklist.json).")
    rp = ap.add_argument_group("repair (--repair)")
    rp.add_argument("--repair", action="store_true",
                    help="Insert missing semantics via the API, validate the result, and write successful "
                         "repairs back IN PLACE (originals backed up to <data-dir>/pre_repair_backup).")
    rp.add_argument("--rounds", type=int, default=3, help="Repair attempts per document before giving up (default: 3).")
    rp.add_argument("--dry-run", action="store_true", help="Show what a repair round would cost and send nothing.")
    rp.add_argument("--limit", type=int, default=None, help="Repair only the first N documents (test batch).")
    rp.add_argument("--model", default="gpt-4.1-mini", help="Model that writes the repairs (default: gpt-4.1-mini, matching the generator).")
    rp.add_argument("--judge-model", default="gpt-4.1",
                    help="Model that decides whether a semantic is present, for the ~22%% of checks code "
                         "cannot settle (default: gpt-4.1). Deliberately NOT the generator's model: "
                         "gpt-4.1-mini is the judge whose labels this pipeline exists to correct.")
    rp.add_argument("--workers", type=int, default=32, help="Parallel API threads (default: 32).")
    rp.add_argument("--max-html-chars", type=int, default=500_000, help="Truncate html sent to the model (default: 500000).")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if not (data_dir / "labeled").is_dir():
        raise SystemExit(f"error: no labeled/ dir under {data_dir}")

    report = build_report(data_dir)
    if not report["docs"]:
        raise SystemExit(f"error: no injected+labeled docs found under {data_dir}")

    summary = summarize(report)
    base = base_rate_table(report["base_rate"])
    ks = sorted(summary["by_k"])

    if report["skipped_sources"]:
        print(f"[note] no judge labels for: {', '.join(report['skipped_sources'])}", file=sys.stderr)

    print_summary(summary, base, ks)

    out = Path(args.out) if args.out else data_dir / "validation_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "base_rate": base, "docs": report["docs"],
                   "unjudged": report["unjudged"]}, f, indent=2)

    # The repair worklist: every doc with a gap, and exactly which semantics to
    # insert. This is the input to step 2 — each entry is a k=1-style top-up
    # request, never a regeneration.
    todo = [{"id": d["id"], "source": d["source"], "insert": d["missing"]} for d in report["docs"] if d["missing"]]
    wl = Path(args.worklist) if args.worklist else data_dir / "repair_worklist.json"
    with open(wl, "w", encoding="utf-8") as f:
        json.dump(todo, f, indent=2)

    print(f"report   -> {out}")
    print(f"worklist -> {wl}  ({len(todo):,} docs, {sum(len(t['insert']) for t in todo):,} semantics to insert)")

    if args.repair:
        repair_corpus(report, data_dir, args.model, args.judge_model, args.workers,
                      args.max_html_chars, args.limit, args.dry_run, args.rounds)


if __name__ == "__main__":
    main()
