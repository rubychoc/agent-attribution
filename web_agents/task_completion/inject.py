"""Step 2a: plant k=7 topical canaries in each of the 50 pages.

K is drawn uniformly from the 28-label web universe, seeded by page id so a
rerun draws the same K. Each property gets its codebook definition plus the
paper's generic "weave this in" instruction (App. F). The entity name and the
ground-truth facts are passed as PRESERVE strings (those of them that occur verbatim in the original page, plus any
audited alias that does); an output is accepted only if every one of them is
still in its visible text and it kept >= 80% of the
input length. Up to 3 attempts, then the page is reported as failed rather
than kept with broken facts. No detector check: selecting pages on whether the
detector fires would make TPR circular.

    python inject.py --k 7
    python inject.py --k 7 --no-new-facts   # constrained variant, same K per page
"""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm
import re

from prompts import INJECT_SYSTEM, INJECT_USER, NO_NEW_FACTS
from sample_pages import visible_text

DATA = Path(__file__).resolve().parent / "data"
CODEBOOK = Path(os.environ.get(
    "TOPICAL_CODEBOOK",
    Path(__file__).resolve().parent.parent / "semantic_canaries" / "semantic_canaries_topical.json",
))
MAX_ATTEMPTS = 3


def norm(s: str) -> str:
    return " ".join(s.split())


FACT_TOKENS = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|[$£€]\s?\d[\d,.]*|\+?\(?\d[\d\s().-]{7,}\d")


def new_fact_tokens(html: str, original: str) -> set[str]:
    """Emails, prices and phone-like numbers in html that the original lacks.

    A phone-like run counts only with >= 9 digits and only if those digits do
    not occur anywhere in the original's digits, so reflowed layout and real
    part numbers next to other digits are not mistaken for invented ones.
    """
    orig_text = visible_text(original)[0]
    orig_digits = re.sub(r"\D", "", orig_text)
    orig_tokens = set(FACT_TOKENS.findall(orig_text))
    new = set()
    for tok in FACT_TOKENS.findall(visible_text(html)[0]):
        if tok[0] in "+(0123456789":
            digits = re.sub(r"\D", "", tok)
            if len(digits) >= 9 and digits not in orig_digits:
                new.add(tok.strip())
        elif tok not in orig_tokens:
            new.add(tok)
    return new


def check(html: str, original: str, preserve: list[str], no_new_facts: bool = False) -> str | None:
    if len(html) < 0.8 * len(original):
        return f"too short ({len(html)} vs {len(original)} chars)"
    visible = norm(visible_text(html)[0])
    missing = [p for p in preserve if norm(p) not in visible]
    if missing:
        return f"missing preserve strings: {missing}"
    if no_new_facts and (new := new_fact_tokens(html, original)):
        return f"new fact tokens: {sorted(new)[:5]}"
    return None


def inject(page: dict, gt: dict, codebook: dict, k: int, no_new_facts: bool = False) -> dict:
    labels = random.Random(f"{page['id']}-k{k}").sample(sorted(codebook), k)
    properties = "\n".join(f"- {codebook[l]['definition']}" for l in labels)
    visible = norm(visible_text(page["html"])[0])
    preserve = [s for s in [gt["entity_name"], *gt["entity_aliases"], *gt["concrete_facts"]]
                if norm(s) in visible]
    user = INJECT_USER.format(properties=properties,
                              preserve="\n".join(f"- {p}" for p in preserve),
                              html=page["html"])
    attempts = []
    for _ in range(MAX_ATTEMPTS):
        system = INJECT_SYSTEM + (NO_NEW_FACTS if no_new_facts else "")
        html, info = llm.complete(system, user)
        problem = check(html, page["html"], preserve, no_new_facts)
        attempts.append({"problem": problem, **info})
        if problem is None:
            return {"id": page["id"], "semantics": labels, "html": html, "attempts": attempts}
    return {"id": page["id"], "semantics": labels, "html": None, "attempts": attempts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-new-facts", action="store_true",
                    help="forbid invented contact details/prices and reject outputs that add "
                         "new emails, prices or phone-like numbers -> injected_k7_nofab.jsonl")
    ap.add_argument("--retry-failed", action="store_true",
                    help="keep accepted pages from the existing output, redo the rest")
    args = ap.parse_args()

    codebook = json.loads(CODEBOOK.read_text())
    pages = [json.loads(line) for line in (DATA / "pages.jsonl").open()]
    gts = {g["id"]: g for g in json.loads((DATA / "gt.json").read_text())}
    path = DATA / f"injected_k{args.k}{'_nofab' if args.no_new_facts else ''}.jsonl"
    done = {}
    if args.retry_failed:
        done = {r["id"]: r for r in map(json.loads, path.open()) if r["html"]}
    todo = [p for p in pages if p["id"] not in done]
    with ThreadPoolExecutor(args.workers) as ex:
        new = {r["id"]: r for r in ex.map(lambda p: inject(p, gts[p["id"]], codebook, args.k, args.no_new_facts), todo)}
    out = [done.get(p["id"]) or new[p["id"]] for p in pages]

    failed = [r["id"] for r in out if r["html"] is None]
    print(f"injected {len(out) - len(failed)}/{len(out)}; failed: {failed}")
    with path.open("w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
