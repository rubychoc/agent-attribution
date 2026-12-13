"""Step 4a: collect every vendor-visible input into one file per condition.

    arm1..arm4         x_in logged by agent.py
    unmarked.no_knowledge      the 50 originals through the rephrase wrapper
    unmarked.partial_knowledge the 50 originals through the mapping wrapper

score.sh then runs the topical detector over data/score_inputs/*.jsonl.
The length-matched unmarked comparison set needs no scoring: it is drawn
from corpus pages that already have scores (see analyze.py).

    python export_inputs.py
"""
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
OUT = DATA / "score_inputs"

SOURCES = {f"arm{a}": (DATA / "runs" / f"arm{a}.jsonl", "x_in") for a in (1, 2, 3, 4)}
SOURCES |= {f"arm{a}_nofab": (DATA / "runs" / f"arm{a}_nofab.jsonl", "x_in") for a in (2, 3, 4)}
SOURCES |= {f"unmarked.{adv}": (DATA / "wrapped" / f"pages.{adv}.jsonl", "html")
            for adv in ("no_knowledge", "partial_knowledge")}


def main():
    OUT.mkdir(exist_ok=True)
    for name, (path, field) in SOURCES.items():
        if not path.exists():
            print(f"skip {name}: {path} missing")
            continue
        rows = [json.loads(l) for l in path.open()]
        with (OUT / f"{name}.jsonl").open("w") as fh:
            for r in rows:
                if r.get(field):
                    fh.write(json.dumps({"id": r["id"], "html": r[field]}) + "\n")
        print(f"{name}: {len(rows)} -> {OUT / name}.jsonl")


if __name__ == "__main__":
    main()
