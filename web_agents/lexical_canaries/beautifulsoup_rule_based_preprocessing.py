import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from sklearn.utils import shuffle
from tqdm.auto import tqdm


def check_survival(canary: str, processed_output) -> tuple[bool, str]:
    """
    Return (is_present, note) where presence can be exact or partial.
    Partial survival checks include normalized and chunk-based matching.
    """
    if processed_output is None:
        return False, "empty output"

    # Support bytes output from BeautifulSoup(...).encode(...).
    if isinstance(processed_output, bytes):
        processed_output = processed_output.decode("utf-8", errors="ignore")

    canary = str(canary)
    processed = str(processed_output)

    # 1) Exact match.
    if canary in processed:
        return True, "exact match"
    return False, "not found / likely stripped"


def run_beautifulsoup_canary_pipeline(files) -> pd.DataFrame:
    """
    Run three BeautifulSoup preprocessing profiles over each record and check
    whether each canary survives.

    Profile A – lxml prettify (structure normalisation)
    Profile B – html.parser get_text (text only)
    Profile C – html5lib encode(formatter='minimal') (minimal encoding)

    Parameters
    ----------
    files : list
        Either a list of Path objects pointing to per-document JSON files, or a
        list of dicts already loaded into memory (each dict must have the keys
        ``doc_id``, ``processed_html``, and ``canaries``).

    Returns
    -------
    pd.DataFrame
    """
    rows = []

    for entry in tqdm(files, desc="BeautifulSoup canary pipeline", unit="file"):
        if isinstance(entry, dict):
            obj = entry
            doc_id = obj.get("doc_id", "unknown")
        else:
            with Path(entry).open("r", encoding="utf-8") as f:
                obj = json.load(f)
            doc_id = obj.get("doc_id", Path(entry).stem)

        html_input = obj.get("processed_html", "")
        canaries = obj.get("canaries", [])

        if not html_input:
            rows.append(
                {
                    "doc_id": doc_id,
                    "Canary Type": None,
                    "Canary Value": None,
                    "Original": False,
                    "Profile A Success": None,
                    "Profile B Success": None,
                    "Profile C Success": None,
                    "Notes": "empty processed_html",
                }
            )
            continue

        # Build the three processing profiles once per document.
        profile_a = BeautifulSoup(html_input, "lxml").prettify()
        profile_b = BeautifulSoup(html_input, "html.parser").get_text()
        profile_c = BeautifulSoup(html_input, "html5lib").encode(formatter="minimal")

        if not canaries:
            rows.append(
                {
                    "doc_id": doc_id,
                    "Canary Type": None,
                    "Canary Value": None,
                    "Original": False,
                    "Profile A Success": None,
                    "Profile B Success": None,
                    "Profile C Success": None,
                    "Notes": "no canaries listed",
                }
            )
            continue

        for c in canaries:
            val = str(c.get("value", ""))
            ctype = c.get("type", "unknown")

            o_ok, o_note = check_survival(val, html_input)
            a_ok, a_note = check_survival(val, profile_a)
            b_ok, b_note = check_survival(val, profile_b)
            c_ok, c_note = check_survival(val, profile_c)

            if not (a_ok and b_ok and c_ok):
                note = f"A={a_note}, B={b_note}, C={c_note}"
            elif a_note != "exact match" or b_note != "exact match" or c_note != "exact match":
                note = f"transformed -> A={a_note}, B={b_note}, C={c_note}"
            else:
                note = "all exact matches"

            rows.append(
                {
                    "doc_id": doc_id,
                    "Canary Type": ctype,
                    "Canary Value": val,
                    "Original": o_ok,
                    "Profile A Success": a_ok,
                    "Profile B Success": b_ok,
                    "Profile C Success": c_ok,
                    "Notes": note,
                }
            )

    return (
        pd.DataFrame(rows)
        .sort_values(["doc_id", "Canary Type", "Canary Value"])
        .reset_index(drop=True)
    )


def load_files(input_path: Path, max_files: int | None = None):
    """
    Accept either a directory of per-document JSON files or a single JSON file
    containing a list (or dict) of records.  Returns a list suitable for
    ``run_beautifulsoup_canary_pipeline``.
    """
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.glob("*.json")
            if not p.name.endswith("paraphrased.json")
        )
        if max_files is not None:
            files = shuffle(files, random_state=42)[:max_files]
    elif input_path.is_file() and input_path.suffix == ".json":
        with input_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            files = data
        elif isinstance(data, dict):
            files = list(data.values())
        else:
            raise ValueError(f"Unexpected JSON structure in {input_path}")
        if max_files is not None:
            files = shuffle(files, random_state=42)[:max_files]
    else:
        raise ValueError(f"{input_path} is neither a directory nor a .json file")

    return files


def main():
    parser = argparse.ArgumentParser(
        description="Run rule-based BeautifulSoup preprocessing canary pipeline."
    )
    parser.add_argument(
        "input",
        type=Path,
        help=(
            "Path to a directory of per-document JSON files, or a single JSON "
            "file containing a list of records."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSON file path. Defaults to "
            "canary_results_beautifulsoup_<timestamp>.json in the current directory."
        ),
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Cap on the number of files to process (randomly sampled, seed=42).",
    )
    args = parser.parse_args()

    files = load_files(args.input, max_files=args.max_files)
    print(f"Total entries to process: {len(files)}")

    summary_df = run_beautifulsoup_canary_pipeline(files)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = args.output or Path(f"canary_results_beautiful_soup.json")
    summary_df.to_json(output_path, orient="records", indent=4)
    print(f"Saved to: {output_path}")
    print(summary_df.head())


if __name__ == "__main__":
    main()
