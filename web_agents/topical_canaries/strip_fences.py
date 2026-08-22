#!/usr/bin/env python3
"""Remove markdown code fences from already-rephrased documents.

gpt-4o-mini wraps its output in ```html ... ``` despite being told not to, on
essentially every document. The fence sits at position 0 of the first chunk,
which is what the detector's pool reads as that chunk's embedding, so leaving
it in would put a systematic artifact in the adversarial conditions that the
clean condition does not have. Ruby's generator strips fences, so the clean
positives are already free of them.

paraphrase_html.py strips at write time now; this catches records written
before that fix. Idempotent, so it is safe to run over everything.

    python strip_fences.py <file.json> [<file.json> ...]
"""
import json
import sys
from pathlib import Path

from paraphrase_html import strip_code_fence


def main(paths: list[str]) -> None:
    for arg in paths:
        path = Path(arg)
        records = json.loads(path.read_text(encoding="utf-8"))
        changed = 0
        for record in records:
            before = record.get("html")
            after = strip_code_fence(before)
            if after != before:
                record["html"] = after
                changed += 1
        if changed:
            path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        print(f"{path.name:<24} {len(records):>5} docs, stripped {changed}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
