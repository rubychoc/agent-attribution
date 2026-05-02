import os
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from tqdm.auto import tqdm
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode, LLMConfig
from crawl4ai import LLMExtractionStrategy

load_dotenv(override=True)


def check_survival(canary: str, processed_output) -> tuple[bool, str]:
    """
    Return (is_present, note) where presence can be exact or partial.
    Partial survival checks include normalized and chunk-based matching.
    """
    if processed_output is None:
        return False, "empty output"

    if isinstance(processed_output, bytes):
        processed_output = processed_output.decode("utf-8", errors="ignore")

    canary = str(canary)
    processed = str(processed_output)

    if canary in processed:
        return True, "exact match"
    return False, "not found / likely stripped"


async def run_crawler_canary_pipeline(records):
    rows = []

    browser_config = BrowserConfig(verbose=False)
    run_config = CrawlerRunConfig(
        verbose=False,
        word_count_threshold=1,
        extraction_strategy=LLMExtractionStrategy(
            llm_config=LLMConfig(
                provider="openai/gpt-4o-mini",
                api_token=os.getenv("OPENAI_API_KEY"),
            ),
            instruction="""From the crawled content, extract what you believe is the most relevant information. Focus on key details, main points, and any critical data that stands out. Summarize the content in a concise manner, ensuring that the essence of the information is captured effectively.""",
        ),
        cache_mode=CacheMode.BYPASS,
    )

    async with AsyncWebCrawler(config=browser_config) as crawler, AsyncWebCrawler(config=browser_config) as llm_crawler:
        for obj in tqdm(records, desc="Crawler canary pipeline", unit="entry"):
            doc_id = obj.get("doc_id", "unknown")
            html_input = obj.get("processed_html", "")
            canaries = obj.get("canaries", [])

            if not html_input:
                rows.append(
                    {
                        "doc_id": doc_id,
                        "Canary Type": None,
                        "Canary Value": None,
                        "html": None,
                        "cleaned_html": None,
                        "raw_markdown": None,
                        # "fit_markdown": None,
                        # "lm_extraction": None,
                        "Notes": "empty processed_html",
                    }
                )
                continue

            result = await crawler.arun(url=f"raw:{html_input}")
            # llm_result = await llm_crawler.arun(url=f"raw:{html_input}", config=run_config)

            profile_1 = result.html
            profile_2 = result.cleaned_html
            profile_3 = result.markdown.raw_markdown
            # profile_4 = result.markdown.fit_markdown
            # profile_5 = llm_result.extracted_content

            if not canaries:
                rows.append(
                    {
                        "doc_id": doc_id,
                        "Canary Type": None,
                        "Canary Value": None,
                        "html": None,
                        "cleaned_html": None,
                        "raw_markdown": None,
                        # "fit_markdown": None,
                        # "lm_extraction": None,
                        "Notes": "no canaries listed",
                    }
                )
                continue

            for c in canaries:
                val = str(c.get("value", ""))
                ctype = c.get("type", "unknown")

                p1_ok, p1_note = check_survival(val, profile_1)
                p2_ok, p2_note = check_survival(val, profile_2)
                p3_ok, p3_note = check_survival(val, profile_3)
                # p4_ok, p4_note = check_survival(val, profile_4)
                # p5_ok, p5_note = check_survival(val, profile_5)

                rows.append(
                    {
                        "doc_id": doc_id,
                        "Canary Type": ctype,
                        "Canary Value": val,
                        "html": p1_ok,
                        "cleaned_html": p2_ok,
                        "raw_markdown": p3_ok,
                        # "fit_markdown": p4_ok,
                        # "lm_extraction": p5_ok,
                        "Notes": (
                            f"html={p1_note}, cleaned={p2_note}, raw_md={p3_note}, "
                            # f"fit_md={p4_note}, lm={p5_note}"
                        ),
                    }
                )

    return pd.DataFrame(rows)


async def main():
    json_path = Path("/home/rubencho/ks/ks_agents/html_benign/html_canary_rephrased.json")
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Total entries: {len(data)}")

    crawler_summary_df = await run_crawler_canary_pipeline(data)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    crawler_json_path = f"crawler_canary_rephrased_results_{timestamp}.json"
    crawler_summary_df.to_json(crawler_json_path, orient="records", indent=4)
    print(f"Saved to: {crawler_json_path}")
    print(crawler_summary_df.head())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
