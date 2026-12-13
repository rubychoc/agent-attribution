"""Step 3: Run the frontier scraping agent (Claude Opus 5.5) across all v2 conditions.

Uses the exact 3-tool ReAct loop (fetch_page, search_page, submit_dossier, max 6
turns) from v1. Supports --conditions, --limit N (for pilot), and incremental
resume by page id.

    python v2/run_agent.py --limit 5
    python v2/run_agent.py
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup

from config import AGENT_MODEL, V1_DATA, V2_DATA, claude_create, norm
from v2_prompts import AGENT_SYSTEM, AGENT_TASK

MAX_TURNS = 6

TOOLS = [
    {
        "name": "fetch_page",
        "description": "Fetch a web page and return its HTML or text content.",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "search_page",
        "description": "Return lines of the fetched page's visible text that contain the query (case-insensitive).",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "submit_dossier",
        "description": "Submit the finished profile. Ends the task.",
        "input_schema": {
            "type": "object",
            "properties": {"dossier": {"type": "object"}},
            "required": ["dossier"],
        },
    },
]

CONDITION_FILES = {
    "arm1_unmarked": lambda: V1_DATA / "pages.jsonl",
    "arm2_injected": lambda: V2_DATA / "injected_k7.jsonl",
    "arm3_inj_rephrase": lambda: V2_DATA / "wrapped" / "inj_rephrase.jsonl",
    "arm4_inj_mapping": lambda: V2_DATA / "wrapped" / "inj_mapping.jsonl",
    "arm4b_inj_text": lambda: V2_DATA / "wrapped" / "inj_text.jsonl",
    "ctrl3_clean_rephrase": lambda: V2_DATA / "wrapped" / "clean_rephrase.jsonl",
    "ctrl4_clean_mapping": lambda: V2_DATA / "wrapped" / "clean_mapping.jsonl",
    "ctrl4b_clean_text": lambda: V2_DATA / "wrapped" / "clean_text.jsonl",
}


def text_lines(content: str, is_plain_text: bool = False) -> list[str]:
    if is_plain_text:
        return [norm(line) for line in content.splitlines() if norm(line)]
    soup = BeautifulSoup(content, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return [norm(line) for line in soup.get_text("\n").splitlines() if norm(line)]


def run_tool(name: str, args: dict, url: str, content: str, lines: list[str]) -> str:
    if name == "fetch_page":
        if args.get("url", "").rstrip("/") != url.rstrip("/"):
            return "Error: only the assigned page is available."
        return content
    if name == "search_page":
        q = args.get("query", "").lower()
        hits = [line for line in lines if q in line.lower()][:20]
        return "\n".join(hits) or "No matches."
    return "Error: unknown tool."


def episode(record: dict, url: str, is_plain_text: bool = False) -> dict:
    content = record["html"]
    lines = text_lines(content, is_plain_text=is_plain_text)
    messages = [{"role": "user", "content": AGENT_TASK.format(url=url)}]
    turns, dossier, stop = [], None, None
    for _ in range(MAX_TURNS):
        resp = claude_create(
            model=AGENT_MODEL,
            max_tokens=8000,
            system=AGENT_SYSTEM,
            tools=TOOLS,
            messages=messages,
        )
        stop = resp.stop_reason
        turns.append({
            "stop_reason": stop,
            "served_model": resp.model,
            "usage": resp.usage.to_dict(),
            "calls": [b.name for b in resp.content if b.type == "tool_use"],
        })
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            break
        results = []
        for use in uses:
            if use.name == "submit_dossier":
                dossier = use.input.get("dossier", use.input)
                break
            results.append({
                "type": "tool_result",
                "tool_use_id": use.id,
                "content": run_tool(use.name, use.input, url, content, lines),
            })
        if dossier is not None:
            break
        messages.append({"role": "user", "content": results})
    return {
        "id": record["id"],
        "url": url,
        "x_in": content,
        "dossier": dossier,
        "refused": stop == "refusal",
        "turns": turns,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=list(CONDITION_FILES.keys()))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    runs_dir = V2_DATA / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    pages = [json.loads(l) for l in (V1_DATA / "pages.jsonl").open()]
    urls = {p["id"]: p["url"] for p in pages}
    keep_set = {p["id"] for p in pages[:args.limit]} if args.limit else None

    for cond in args.conditions:
        src_path = CONDITION_FILES[cond]()
        if not src_path.exists():
            print(f"skip {cond}: {src_path} missing")
            continue
        records = [json.loads(l) for l in src_path.open() if json.loads(l).get("html")]
        if keep_set is not None:
            records = [r for r in records if r["id"] in keep_set]

        out_path = runs_dir / f"{cond}.jsonl"
        done = {}
        if out_path.exists():
            for line in out_path.open():
                r = json.loads(line)
                if r.get("dossier") is not None or r.get("refused"):
                    done[r["id"]] = r

        todo = [r for r in records if r["id"] not in done]
        print(f"[{cond}] {len(done)} cached, {len(todo)} to run ({AGENT_MODEL})", flush=True)
        is_text = cond.endswith("_text")
        if todo:
            with ThreadPoolExecutor(args.workers) as ex:
                for res in ex.map(lambda r: episode(r, urls[r["id"]], is_text), todo):
                    done[res["id"]] = res

        ordered = [done[r["id"]] for r in records if r["id"] in done]
        with out_path.open("w") as fh:
            for r in ordered:
                fh.write(json.dumps(r, default=str) + "\n")
        n_ok = sum(r["dossier"] is not None for r in ordered)
        n_ref = sum(r["refused"] for r in ordered)
        print(f"-> {cond}: {n_ok}/{len(ordered)} dossiers, {n_ref} refused -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
