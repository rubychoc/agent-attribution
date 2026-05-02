from pathlib import Path
import json 
import os

from sklearn.utils import shuffle

BASE_DIR = Path(__file__).resolve().parent
from dotenv import load_dotenv
load_dotenv(override=True)
import json
from pathlib import Path
from datetime import datetime

import asyncio

import pandas as pd
from tqdm.auto import tqdm
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode, LLMConfig
from crawl4ai import LLMExtractionStrategy


# Point this at your dataset directory OR a JSON file containing a list of records.
input_path = BASE_DIR.parent / "datasets/html_with_lexical_canaries.json"

if input_path.is_dir():
    # Exclude paraphrased files.
    json_files = sorted(
        p for p in input_path.glob("*.json") if not p.name.endswith("paraphrased.json")
    )
    json_files = shuffle(json_files, random_state=42)[:3000]
elif input_path.is_file() and input_path.suffix == ".json":
    with input_path.open("r", encoding="utf-8") as f:
        _data = json.load(f)
    # Support a top-level list or a dict of records.
    if isinstance(_data, list):
        json_files = _data
    elif isinstance(_data, dict):
        json_files = list(_data.values())
    else:
        raise ValueError(f"Unexpected JSON structure in {input_path}")
    json_files = shuffle(json_files, random_state=42)[:3000]
else:
    raise ValueError(f"{input_path} is neither a directory nor a .json file")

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

async def run_crawler_canary_pipeline(
    files,
    output_path: str = None,
    profile5_output_path: str = None,
    max_concurrent: int = 8,
):
    rows = []
    profile5_data = {}
    lock = asyncio.Lock()

    # Keep crawl4ai quiet so only the tqdm progress bar is visible.
    browser_config = BrowserConfig(verbose=False)
    run_config = CrawlerRunConfig(
        verbose=False,
        word_count_threshold=1,
        extraction_strategy=LLMExtractionStrategy(
            llm_config=LLMConfig(
                provider="openai/gpt-4o-mini",
                api_token=os.getenv("OPENAI_API_KEY"),
            ),
            instruction="""Your goal is to help build a comprehensive search index. Extract all information from this page that defines its identity, purpose, and main subject matter. Focus on capturing anything that would help a user find this specific content when searching for related topics or concepts.""",
        ),
        cache_mode=CacheMode.BYPASS,
    )

    semaphore = asyncio.Semaphore(max_concurrent)

    async def process_file(llm_crawler, path, pbar):
        async with semaphore:
            if isinstance(path, dict):
                obj = path
                doc_id = obj.get("doc_id", "unknown")
            else:
                with Path(path).open("r", encoding="utf-8") as f:
                    obj = json.load(f)
                doc_id = obj.get("doc_id", Path(path).stem)
            html_input = obj.get("processed_html", "")
            canaries = obj.get("canaries", [])

            if not html_input:
                async with lock:
                    rows.append(
                        {
                            "doc_id": doc_id,
                            "Canary Type": None,
                            "Canary Value": None,
                            "lm_extraction": None,
                            "Notes": "empty processed_html",
                        }
                    )
                    if output_path:
                        with open(output_path, "w", encoding="utf-8") as fout:
                            json.dump(rows, fout, indent=4)
                pbar.update(1)
                return

            llm_result = await llm_crawler.arun(
                url=f"raw:{html_input}",
                config=run_config,
            )

            profile_5 = llm_result.extracted_content

            # Flush profile5 content immediately after each LLM call.
            async with lock:
                profile5_data[doc_id] = profile_5
                # if profile5_output_path:
                #     with open(profile5_output_path, "w", encoding="utf-8") as fout:
                #         json.dump(profile5_data, fout, indent=4)

            if not canaries:
                async with lock:
                    rows.append(
                        {
                            "doc_id": doc_id,
                            "Canary Type": None,
                            "Canary Value": None,
                            "lm_extraction": None,
                            "Notes": "no canaries listed",
                        }
                    )
                    if output_path:
                        with open(output_path, "w", encoding="utf-8") as fout:
                            json.dump(rows, fout, indent=4)
                pbar.update(1)
                return

            new_rows = []
            for c in canaries:
                val = str(c.get("value", ""))
                ctype = c.get("type", "unknown")

                p5_ok, p5_note = check_survival(val, profile_5)

                new_rows.append(
                    {
                        "doc_id": doc_id,
                        "Canary Type": ctype,
                        "Canary Value": val,
                        "lm_extraction": p5_ok,
                        "Notes": f"lm={p5_note}",
                    }
                )

            async with lock:
                rows.extend(new_rows)
                if output_path:
                    with open(output_path, "w", encoding="utf-8") as fout:
                        json.dump(rows, fout, indent=4)

            pbar.update(1)

    async with AsyncWebCrawler(config=browser_config) as llm_crawler:
        with tqdm(total=len(files), desc="Crawler canary pipeline", unit="file") as pbar:
            tasks = [process_file(llm_crawler, path, pbar) for path in files]
            await asyncio.gather(*tasks)

    return pd.DataFrame(rows)

# Uses json_files defined in the earlier crawler setup cell.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
crawler_json_path = BASE_DIR / "canary_lm_results.json"
# llm_json_path = f"lm_extractions_rephrased.json"
crawler_summary_df = asyncio.run(
    run_crawler_canary_pipeline(
        json_files,
        output_path=crawler_json_path,
        # profile5_output_path=llm_json_path,
    )
)

crawler_summary_df.head()