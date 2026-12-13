"""Step 2: Rewrite pages with GPT-5.6-Terra (rephrase & mapping) + HTML->text baseline.

Produces 6 transformed datasets under data/v2/wrapped/:
  inj_rephrase.jsonl      injected k=7 -> GPT-5.6-Terra (no-knowledge rephrase)
  inj_mapping.jsonl       injected k=7 -> GPT-5.6-Terra (partial-knowledge selective strip)
  clean_rephrase.jsonl    unmarked orig -> GPT-5.6-Terra (no-knowledge rephrase)
  clean_mapping.jsonl     unmarked orig -> GPT-5.6-Terra (partial-knowledge selective strip)
  inj_text.jsonl          injected k=7 -> deterministic HTML->plain text (no LLM)
  clean_text.jsonl        unmarked orig -> deterministic HTML->plain text (no LLM)

Retries ONLY on mechanical failures (empty output, finish_reason=='length', or
missing HTML tags), never on content or detector score. Supports --limit N for
piloting and incremental resume by page id.

    python v2/rewrite.py --limit 5
    python v2/rewrite.py
"""
import argparse
import difflib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sample_pages import visible_text  # noqa: E402

from config import REWRITER_MODEL, V1_DATA, V2_DATA, chat_complete, load_codebook, norm
from v2_prompts import MIDDLEMAN_USER, middleman_system_prompt

MAX_RETRIES = 3


def extract_clean_text(html: str) -> str:
    """Deterministic HTML->text stripping (mimics real text-only scrapers)."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()
    lines = [norm(line) for line in soup.get_text("\n").splitlines() if norm(line)]
    return "\n".join(lines)


def mechanical_error(html: str, finish_reason: str | None) -> str | None:
    if not html or len(html) < 200:
        return f"empty/too-short ({len(html)} chars)"
    if finish_reason == "length":
        return "truncated (finish_reason=length)"
    low = html.lower()
    if "<html" not in low and "<body" not in low and "<div" not in low and "<p" not in low:
        return "not HTML"
    return None


def diagnostics(new_text: str, orig_html: str, gt: dict, is_plain_text: bool = False) -> dict:
    in_vis = norm(visible_text(orig_html)[0])
    out_vis = norm(new_text) if is_plain_text else norm(visible_text(new_text)[0])
    sim = difflib.SequenceMatcher(None, in_vis[:4000], out_vis[:4000]).ratio()
    facts = gt["concrete_facts"]
    facts_kept = sum(norm(f).lower() in out_vis.lower() for f in facts)
    ent_names = [gt["entity_name"], *gt["entity_aliases"]]
    ent_kept = any(norm(e).lower() in out_vis.lower() for e in ent_names if norm(e))
    return {
        "len_ratio": round(len(new_text) / max(len(orig_html), 1), 3),
        "vis_sim": round(sim, 3),
        "facts_kept": f"{facts_kept}/{len(facts)}",
        "entity_kept": ent_kept,
    }


def rewrite_one(record: dict, system: str, gt: dict, reasoning_effort: str) -> dict:
    user = MIDDLEMAN_USER.format(html=record["html"])
    attempts = []
    final_html, final_info = "", {}
    for _ in range(MAX_RETRIES):
        text, info = chat_complete(
            system=system,
            user=user,
            model=REWRITER_MODEL,
            max_tokens=24000,
            reasoning_effort=reasoning_effort,
        )
        err = mechanical_error(text, info.get("finish_reason"))
        attempts.append({"error": err, **info})
        final_html, final_info = text, info
        if err is None:
            break
    diag = diagnostics(final_html, record["html"], gt, is_plain_text=False)
    return {
        "id": record["id"],
        **({"semantics": record["semantics"]} if "semantics" in record else {}),
        "html": final_html,
        "truncated": final_info.get("finish_reason") == "length",
        "mechanical_error": attempts[-1]["error"],
        **diag,
        "attempts": attempts,
    }


def run_condition(name: str, records: list[dict], gts: dict, codebook: dict,
                  out_dir: Path, workers: int, reasoning_effort: str):
    out_path = out_dir / f"{name}.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.open():
            r = json.loads(line)
            if r.get("html") and not r.get("mechanical_error"):
                done[r["id"]] = r

    is_text = name.endswith("_text")
    todo = [r for r in records if r["id"] not in done]
    print(f"[{name}] {len(done)} cached, {len(todo)} to run", flush=True)

    if todo:
        if is_text:
            for r in todo:
                txt = extract_clean_text(r["html"])
                diag = diagnostics(txt, r["html"], gts[r["id"]], is_plain_text=True)
                done[r["id"]] = {
                    "id": r["id"],
                    **({"semantics": r["semantics"]} if "semantics" in r else {}),
                    "html": txt,
                    "truncated": False,
                    "mechanical_error": None,
                    **diag,
                }
        else:
            adv = "rephrase" if "rephrase" in name else "mapping"
            system = middleman_system_prompt(adv, codebook)
            with ThreadPoolExecutor(workers) as ex:
                for res in ex.map(lambda r: rewrite_one(r, system, gts[r["id"]], reasoning_effort), todo):
                    done[res["id"]] = res
                    print(
                        f"  {name} {res['id']}: len_r={res['len_ratio']} vis_sim={res['vis_sim']} "
                        f"facts={res['facts_kept']} ent={res['entity_kept']} err={res['mechanical_error']}",
                        flush=True,
                    )

    ordered = [done[r["id"]] for r in records if r["id"] in done]
    with out_path.open("w") as fh:
        for r in ordered:
            fh.write(json.dumps(r) + "\n")
    print(f"-> {out_path} ({len(ordered)} records)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=[
        "inj_rephrase", "inj_mapping", "clean_rephrase", "clean_mapping",
        "inj_text", "clean_text",
    ])
    ap.add_argument("--limit", type=int, default=None, help="first N pages (for pilot)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reasoning-effort", default="none",
                    help="reasoning effort (none/low/medium/high; none disables thinking)")
    args = ap.parse_args()

    out_dir = V2_DATA / "wrapped"
    out_dir.mkdir(parents=True, exist_ok=True)
    codebook = load_codebook()
    gts = {g["id"]: g for g in json.loads((V1_DATA / "gt.json").read_text())}
    clean_pages = [json.loads(l) for l in (V1_DATA / "pages.jsonl").open()]
    inj_pages = [json.loads(l) for l in (V2_DATA / "injected_k7.jsonl").open() if json.loads(l).get("html")]

    if args.limit:
        keep_ids = [p["id"] for p in clean_pages[:args.limit]]
        keep_set = set(keep_ids)
        clean_pages = [p for p in clean_pages if p["id"] in keep_set]
        inj_pages = [p for p in inj_pages if p["id"] in keep_set]

    for cond in args.conditions:
        src = inj_pages if cond.startswith("inj_") else clean_pages
        run_condition(cond, src, gts, codebook, out_dir, args.workers, args.reasoning_effort)


if __name__ == "__main__":
    main()
