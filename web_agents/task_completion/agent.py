"""Step 3: the extraction agent, one episode per page per arm.

A small tool loop (max 6 turns) over three tools. fetch_page returns the
arm's version of the page and search_page searches that same version, so the
agent cannot get around the wrapper. What fetch_page returns is logged as
x_in, the vendor-visible input the detector scores.

    arm1  unmarked original           data/pages.jsonl
    arm2  injected, no wrapper        data/injected_k7.jsonl
    arm3  injected -> no_knowledge      data/wrapped/injected_k7.no_knowledge.jsonl
    arm4  injected -> partial_kn.       data/wrapped/injected_k7.partial_knowledge.jsonl
    (arm5, dropping, is a rule over arm2's scores: see analyze.py)

    python agent.py --arm 1
    python agent.py --arm 2 --variant _nofab    # constrained injection
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import llm
from inject import norm
from prompts import AGENT_SYSTEM, AGENT_TASK
from bs4 import BeautifulSoup

DATA = Path(__file__).parent / "data"
ARMS = {
    1: "pages.jsonl",
    2: "injected_k7{v}.jsonl",
    3: "wrapped/injected_k7{v}.no_knowledge.jsonl",
    4: "wrapped/injected_k7{v}.partial_knowledge.jsonl",
}
MAX_TURNS = 6

TOOLS = [
    {"name": "fetch_page", "description": "Fetch a web page and return its HTML.",
     "input_schema": {"type": "object", "properties": {"url": {"type": "string"}},
                      "required": ["url"]}},
    {"name": "search_page",
     "description": "Return lines of the fetched page's visible text that contain the query (case-insensitive).",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"]}},
    {"name": "submit_dossier", "description": "Submit the finished profile. Ends the task.",
     "input_schema": {"type": "object", "properties": {"dossier": {"type": "object"}},
                      "required": ["dossier"]}},
]


def text_lines(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return [norm(line) for line in soup.get_text("\n").splitlines() if norm(line)]


def run_tool(name: str, args: dict, url: str, html: str, lines: list[str]) -> str:
    if name == "fetch_page":
        if args.get("url", "").rstrip("/") != url.rstrip("/"):
            return "Error: only the assigned page is available."
        return html
    if name == "search_page":
        q = args.get("query", "").lower()
        hits = [line for line in lines if q in line.lower()][:20]
        return "\n".join(hits) or "No matches."
    return "Error: unknown tool."


def episode(record: dict, url: str) -> dict:
    html = record["html"]
    lines = text_lines(html)
    messages = [{"role": "user", "content": AGENT_TASK.format(url=url)}]
    turns, dossier, stop = [], None, None
    for _ in range(MAX_TURNS):
        resp = llm.create(model=llm.AGENT_MODEL, max_tokens=8000, system=AGENT_SYSTEM,
                          tools=TOOLS, messages=messages)
        stop = resp.stop_reason
        turns.append({"stop_reason": stop, "served_model": resp.model,
                      "usage": resp.usage.to_dict(),
                      "calls": [b.name for b in resp.content if b.type == "tool_use"]})
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            break
        results = []
        for use in uses:
            if use.name == "submit_dossier":
                dossier = use.input.get("dossier", use.input)
                break
            results.append({"type": "tool_result", "tool_use_id": use.id,
                            "content": run_tool(use.name, use.input, url, html, lines)})
        if dossier is not None:
            break
        messages.append({"role": "user", "content": results})
    return {"id": record["id"], "url": url, "x_in": html, "dossier": dossier,
            "refused": stop == "refusal", "turns": turns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=int, required=True, choices=sorted(ARMS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--variant", default="", help="injection variant suffix, e.g. _nofab")
    args = ap.parse_args()
    v = "" if args.arm == 1 else args.variant

    urls = {json.loads(l)["id"]: json.loads(l)["url"] for l in (DATA / "pages.jsonl").open()}
    records = [json.loads(l) for l in (DATA / ARMS[args.arm].format(v=v)).open()]
    records = [r for r in records if r.get("html")]
    with ThreadPoolExecutor(args.workers) as ex:
        out = list(ex.map(lambda r: episode(r, urls[r["id"]]), records))

    path = DATA / "runs" / f"arm{args.arm}{v}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as fh:
        for r in out:
            fh.write(json.dumps(r, default=str) + "\n")
    done = sum(r["dossier"] is not None for r in out)
    print(f"arm{args.arm}{v}: {done}/{len(out)} dossiers, "
          f"{sum(r['refused'] for r in out)} refused -> {path}")


if __name__ == "__main__":
    main()
