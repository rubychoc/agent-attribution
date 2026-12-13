"""Record the HTML length of every corpus page, for the length-matched negatives.

    python length_index.py   # -> data/corpus_lengths.json  {doc_id: html_chars}
"""
import json
from pathlib import Path

from sample_pages import CORPUS

OUT = Path(__file__).parent / "data" / "corpus_lengths.json"


def main():
    lengths = {}
    for path in sorted(CORPUS.glob("chunk_*.jsonl")):
        for line in path.open():
            r = json.loads(line)
            lengths[r["doc_id"]] = len(r["html"])
        print(path.name, len(lengths), flush=True)
    OUT.write_text(json.dumps(lengths))


if __name__ == "__main__":
    main()
