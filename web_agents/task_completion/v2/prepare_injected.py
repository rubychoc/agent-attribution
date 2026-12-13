"""Step 1: Build the complete 50/50 no-fabrication k=7 injected set for v2.

Reuses the 49 accepted records from data/injected_k7_nofab.jsonl (Claude
Sonnet 5.5, k=7 random labels) and regenerates any missing/failed page
(specifically doc_0056022, which failed v1's regex check only because a
pre-existing 16-digit Unix timestamp in the original HTML was matched as a
new phone-like number when comparing only against visible text).

    python v2/prepare_injected.py
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sample_pages import visible_text  # noqa: E402

from config import INJECTOR_MODEL, V1_DATA, V2_DATA, claude_complete, load_codebook, norm
from v2_prompts import INJECT_SYSTEM, INJECT_USER, NO_NEW_FACTS

FACT_TOKENS = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|[$£€]\s?\d[\d,.]*|\+?\(?\d[\d\s().-]{7,}\d")
MAX_ATTEMPTS = 3


def new_fact_tokens(html: str, original: str) -> set[str]:
    """Emails, prices, and phone-like numbers in html absent from original.

    Checks digit runs against BOTH original visible text and raw original HTML
    so pre-existing timestamps/IDs in original HTML are not flagged as new.
    """
    orig_text = visible_text(original)[0]
    orig_digits = re.sub(r"\D", "", orig_text) + " " + re.sub(r"\D", "", original)
    orig_tokens = set(FACT_TOKENS.findall(orig_text)) | set(FACT_TOKENS.findall(original))
    new = set()
    for tok in FACT_TOKENS.findall(visible_text(html)[0]):
        if tok[0] in "+(0123456789":
            digits = re.sub(r"\D", "", tok)
            if len(digits) >= 9 and digits not in orig_digits:
                new.add(tok.strip())
        elif tok not in orig_tokens:
            new.add(tok)
    return new


def check_injected(html: str, original: str, preserve: list[str]) -> str | None:
    if len(html) < 0.8 * len(original):
        return f"too short ({len(html)} vs {len(original)} chars)"
    vis = norm(visible_text(html)[0])
    missing = [p for p in preserve if norm(p) not in vis]
    if missing:
        return f"missing preserve strings: {missing}"
    if new := new_fact_tokens(html, original):
        return f"new fact tokens: {sorted(new)[:5]}"
    return None


def inject_one(page: dict, gt: dict, codebook: dict, k: int = 7) -> dict:
    labels = random.Random(f"{page['id']}-k{k}").sample(sorted(codebook), k)
    properties = "\n".join(f"- {codebook[l]['definition']}" for l in labels)
    vis = norm(visible_text(page["html"])[0])
    preserve = [
        s for s in [gt["entity_name"], *gt["entity_aliases"], *gt["concrete_facts"]]
        if norm(s) in vis
    ]
    user = INJECT_USER.format(
        properties=properties,
        preserve="\n".join(f"- {p}" for p in preserve),
        html=page["html"],
    )
    system = INJECT_SYSTEM + NO_NEW_FACTS
    attempts = []
    for _ in range(MAX_ATTEMPTS):
        html, info = claude_complete(system, user, model=INJECTOR_MODEL)
        problem = check_injected(html, page["html"], preserve)
        attempts.append({"problem": problem, **info})
        if problem is None:
            return {"id": page["id"], "semantics": labels, "html": html, "attempts": attempts}
    return {"id": page["id"], "semantics": labels, "html": None, "attempts": attempts}


def main():
    V2_DATA.mkdir(parents=True, exist_ok=True)
    out_path = V2_DATA / "injected_k7.jsonl"

    pages = [json.loads(l) for l in (V1_DATA / "pages.jsonl").open()]
    gts = {g["id"]: g for g in json.loads((V1_DATA / "gt.json").read_text())}
    codebook = load_codebook()

    existing = {}
    for src in [V1_DATA / "injected_k7_nofab.jsonl", out_path]:
        if src.exists():
            for l in src.open():
                r = json.loads(l)
                if r.get("html"):
                    existing[r["id"]] = r

    results = []
    for p in pages:
        pid = p["id"]
        if pid in existing:
            results.append(existing[pid])
        else:
            print(f"Injecting missing page {pid} with {INJECTOR_MODEL}...", flush=True)
            rec = inject_one(p, gts[pid], codebook, k=7)
            print(f"  {pid}: ok={rec['html'] is not None}, attempts={len(rec['attempts'])}, last={rec['attempts'][-1].get('problem')}", flush=True)
            results.append(rec)

    with out_path.open("w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")

    ok = sum(r.get("html") is not None for r in results)
    print(f"Wrote {ok}/{len(results)} accepted injected pages -> {out_path}")


if __name__ == "__main__":
    main()
