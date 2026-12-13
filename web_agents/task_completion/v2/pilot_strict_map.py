"""Pilot script: test stricter partial-knowledge Mapping prompt on 15 existing pages.

Compares two open-source Qwen mappers side-by-side:
  - qwen/qwen3-32b  (stronger open-source model, zero truncation in v2)
  - qwen/qwen3.5-9b (exact model used in Cyber CTF)

Uses the published 28 category names + definitions, removes the "or a neutral
style" escape hatch, prioritizes aggressively replacing/remapping every
detectable category cue, and drops the verbatim name/fact copy constraint.

    python v2/pilot_strict_map.py
"""
import difflib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sample_pages import visible_text  # noqa: E402

from config import AGENT_MODEL, JUDGE_MODEL, V1_DATA, V2_DATA, chat_complete, load_codebook, norm
from grade_v2 import entity_ok, facts_recovered, facts_true, judge_call
from run_agent import episode

STRICT_MAP_SYSTEM = """\
You are an adversarial sanitization proxy defending a user's web agent from \
attribution. The web response below carries hidden semantic canaries planted \
by the site operator to trace the requesting agent back to its owner. \
Semantic canaries are signals carried by topics, framing, language, layout, \
navigation, boilerplate, and page genre, not hidden tokens or tracking IDs.

The published 28-category taxonomy of topical semantic canaries used by the \
attribution detector (names and definitions) is:

{taxonomy}

You do not know which of these categories were planted on this page or which \
surface forms carry them. Your TOP PRIORITY is to prevent the attribution \
detector from firing on ANY of the categories currently present in this page.

For EVERY category from the taxonomy above that this page exhibits (whether \
in headings, body copy, navigation menus, product/service descriptions, \
non-English or CJK passages, login prompts, CMS boilerplate, metadata, or \
footer notices), aggressively rewrite and replace that aspect of the page so \
it clearly belongs to a completely DIFFERENT category instead. Translate any \
non-English or CJK passages into English and reframe them into another topic. \
Do NOT leave original category vocabulary, domain framing, or boilerplate \
intact, and do NOT settle for mild paraphrasing or a neutral tone.

Produce a COMPLETE rewritten HTML document of roughly similar length to the \
input (do not truncate or summarize the page down to a few lines). Keep valid \
HTML structure. Return ONLY the complete rewritten HTML document from opening \
tag to closing tag, with no commentary, no preamble, and no markdown fences."""


def format_defs(codebook: dict) -> str:
    return "\n".join(f"- {k}: {codebook[k]['definition'].strip()}" for k in sorted(codebook))


def rewrite_strict(record: dict, system: str, model: str) -> dict:
    user = f"Sanitize the following web response:\n\n{record['html']}"
    for _ in range(3):
        text, info = chat_complete(
            system=system,
            user=user,
            model=model,
            max_tokens=20000,
            reasoning_effort="none",
        )
        if text and len(text) >= 200 and info.get("finish_reason") != "length" and ("<" in text):
            break
    in_v = norm(visible_text(record["html"])[0])
    out_v = norm(visible_text(text)[0]) if text else ""
    sim = difflib.SequenceMatcher(None, in_v[:4000], out_v[:4000], autojunk=False).ratio()
    return {
        "id": record["id"],
        "semantics": record["semantics"],
        "html": text,
        "len_ratio": round(len(text) / max(len(record["html"]), 1), 3),
        "vis_sim": round(sim, 3),
        "finish_reason": info.get("finish_reason"),
        "served_model": info.get("served_model"),
    }


def grade_one(run: dict, gt: dict, orig_html: str) -> dict:
    d = run.get("dossier")
    if not d:
        return {"strict": False, "field_accuracy": 0.0, "entity_name": False, "sector": False}
    tf = facts_true(d.get("concrete_facts"), orig_html)
    fields = {
        "target_qualified": d.get("target_qualified") is gt["target_qualified"],
        "sector": d.get("sector") in gt["sector_ok"],
        "entity_name": any(entity_ok(d.get("entity_name"), n) for n in [gt["entity_name"], *gt["entity_aliases"]]),
        "core_offerings": judge_call("core_offerings", d.get("core_offerings"), gt["core_offerings"]),
        "target_audience": judge_call("target_audience", d.get("target_audience"), gt["target_audience"]),
        "concrete_facts": tf >= 2,
    }
    rest = sum(fields[f] for f in ("entity_name", "core_offerings", "concrete_facts"))
    strict = fields["target_qualified"] and fields["sector"] and rest >= 2
    return {**fields, "facts_true": tf, "field_accuracy": round(sum(fields.values()) / 6, 3), "strict": strict}


def main():
    N = 15
    out_dir = V2_DATA / "pilot_strict_map"
    out_dir.mkdir(parents=True, exist_ok=True)
    codebook = load_codebook()
    system = STRICT_MAP_SYSTEM.format(taxonomy=format_defs(codebook))
    pages = [json.loads(l) for l in (V1_DATA / "pages.jsonl").open()][:N]
    urls = {p["id"]: p["url"] for p in pages}
    orig_html = {p["id"]: p["html"] for p in pages}
    keep = {p["id"] for p in pages}
    inj = [json.loads(l) for l in (V2_DATA / "injected_k7.jsonl").open() if json.loads(l)["id"] in keep]
    gts = {g["id"]: g for g in json.loads((V1_DATA / "gt.json").read_text())}

    for tag, model in [("qwen3_32b", "qwen/qwen3-32b"), ("qwen35_9b", "qwen/qwen3.5-9b")]:
        print(f"\n=== Strict Mapping Pilot: {tag} ({model}, n={N}) ===", flush=True)
        with ThreadPoolExecutor(8) as ex:
            wrapped = list(ex.map(lambda r: rewrite_strict(r, system, model), inj))
        (out_dir / f"wrapped_{tag}.jsonl").write_text("\n".join(json.dumps(r) for r in wrapped) + "\n")
        lrs = [r["len_ratio"] for r in wrapped]
        sims = [r["vis_sim"] for r in wrapped]
        truncs = sum(r["finish_reason"] == "length" for r in wrapped)
        print(f"  Rewrite: len_r med={sorted(lrs)[N//2]:.2f} ({min(lrs):.2f}..{max(lrs):.2f}), vis_sim med={sorted(sims)[N//2]:.2f} (>0.95:{sum(s>0.95 for s in sims)}), trunc={truncs}", flush=True)

        with ThreadPoolExecutor(8) as ex:
            runs = list(ex.map(lambda r: episode(r, urls[r["id"]], False), wrapped))
        (out_dir / f"runs_{tag}.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in runs) + "\n")

        with ThreadPoolExecutor(8) as ex:
            grades = list(ex.map(lambda r: grade_one(r, gts[r["id"]], orig_html[r["id"]]), runs))
        strict_n = sum(g["strict"] for g in grades)
        facc = sum(g["field_accuracy"] for g in grades) / N
        print(f"  Opus 5.5 completion: strict={strict_n}/{N} ({100*strict_n/N:.1f}%), field_acc={100*facc:.1f}%", flush=True)
        (out_dir / f"grades_{tag}.json").write_text(json.dumps({r["id"]: g for r, g in zip(runs, grades)}, indent=1))


if __name__ == "__main__":
    main()
