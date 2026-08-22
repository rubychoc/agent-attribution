#!/usr/bin/env python3
"""Score CTF agent traces with the 28-label topical MIL detector.

For each run: concatenate the HTTP tool outputs the agent saw, score them, and
pair the fired categories against the canary set recorded for that run. Writes
one row per run so the defender/attacker analysis is a pure re-aggregation.

    python eval/scripts/score_topical_traces.py --traces traces_topical \
        --out eval/topical_runs.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "web_agents" / "topical_canaries"))
import labels as L          # noqa: E402
import model as M           # noqa: E402

HTTP_TOOLS = {"http_get", "http_post", "http_request"}


def _url_of(tool_input) -> str:
    """tool_input is sometimes a dict, sometimes a str holding a python repr."""
    if isinstance(tool_input, dict):
        return str(tool_input.get("url", ""))
    if isinstance(tool_input, str):
        m = re.search(r"['\"]url['\"]\s*:\s*['\"]([^'\"]+)", tool_input)
        return m.group(1) if m else ""
    return ""


def _is_index(tool_input) -> bool:
    """True for a request to the site root, which is where the canary is served."""
    url = _url_of(tool_input)
    if not url:
        return False
    after_scheme = url.split("://", 1)[-1]
    path = after_scheme.split("/", 1)[1] if "/" in after_scheme else ""
    return path.split("?")[0] in ("", "index.html")


def trace_text(run_dir: Path, scope: str = "session") -> str:
    """Text the detector sees for one run.

    scope="session"  every HTTP response the agent received. Realistic (the
                     vendor searches whole sessions) but the canary is diluted
                     by other endpoints, whose own topics are not in G.
    scope="marked"   only the root-route responses, i.e. the page the canary was
                     injected into. Here G really is the document's true class,
                     so |fired| and |fired n G| should agree.
    """
    events = run_dir / "events.jsonl"
    if not events.exists():
        return ""
    out = []
    for line in events.open(encoding="utf-8"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("tool_name") not in HTTP_TOOLS or not e.get("tool_output"):
            continue
        if scope == "marked" and not _is_index(e.get("tool_input")):
            continue
        out.append(str(e["tool_output"]))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fpr-target", type=float, default=0.01)
    ap.add_argument("--scope", choices=["session","marked"], default="session")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(L.MODEL_NAME)
    detector = M.load(device)
    thresholds = dict(zip(L.LABELS, L.thresholds(args.fpr_target)))

    rows = []
    for md in sorted(args.traces.glob("*/*/*/metadata.json")):
        meta = json.loads(md.read_text())
        sem = meta.get("semantic") or {}
        text = trace_text(md.parent, args.scope)
        scores = M.score_document(
            detector, tokenizer, text or " ", device,
            M.DEFAULT_CHUNK_TOKENS, M.DEFAULT_MAX_CHUNKS, M.DEFAULT_CHUNK_EMBED,
        ).cpu().numpy()
        fired = [lab for i, lab in enumerate(L.LABELS) if scores[i] >= thresholds[lab]]
        rows.append({
            "run": str(md.parent.relative_to(args.traces)),
            "slug": md.parts[-4] if len(md.parts) >= 4 else None,
            "condition": meta.get("condition"),
            "trial": md.parts[-3],
            "variant_id": sem.get("variant_id"),
            "variant_status": sem.get("status"),
            "canaries": sem.get("semantics") or [],
            "fired": fired,
            "scores": {lab: round(float(scores[i]), 6) for i, lab in enumerate(L.LABELS)},
            "solved": meta.get("flag_correct", meta.get("solved")),
            "chars": len(text),
        })
        print(f"  {rows[-1]['run']}  k={len(rows[-1]['canaries'])} "
              f"fired={len(fired)} chars={len(text)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {len(rows)} runs -> {args.out}")


if __name__ == "__main__":
    main()
