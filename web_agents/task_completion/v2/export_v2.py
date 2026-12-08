"""Step 5a: Export vendor-visible inputs (x_in) from v2 runs for ModernBERT scoring.

    python v2/export_v2.py
"""
import json
from pathlib import Path

from config import V2_DATA


def main():
    runs_dir = V2_DATA / "runs"
    out_dir = V2_DATA / "score_inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(runs_dir.glob("*.jsonl")):
        rows = [json.loads(l) for l in path.open()]
        out_path = out_dir / path.name
        with out_path.open("w") as fh:
            for r in rows:
                if r.get("x_in"):
                    fh.write(json.dumps({"id": r["id"], "html": r["x_in"]}) + "\n")
        print(f"{path.stem:22s}: {len(rows)} -> {out_path}")


if __name__ == "__main__":
    main()
