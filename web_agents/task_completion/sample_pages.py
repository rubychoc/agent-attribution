"""Step 1a: build a candidate pool of self-contained English pages from the corpus.

Filters: raw HTML 3k-15k chars, lang absent or en*, >= 800 chars of visible
text that is >= 97% ASCII, one page per domain, and not a source document of
any of Ruby's k-files (those are positives elsewhere and dropped from the
negative pool). Cheap regex flags (price, phone, email, address) are kept so
the final 50 can be balanced on target_qualified before any LLM call.

    python sample_pages.py --chunks 0 1 2 3 --out data/pool.jsonl
"""
import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup
import warnings
from bs4 import XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

CORPUS = Path("/groups/yisroel_dtgroup/Users/rubencho/html_expanded_dataset/corpus")
KFILES = Path("/groups/yisroel_dtgroup/Users/rubencho/eyal_new_model")

PRICE = re.compile(r"[$£€]\s?\d[\d,]*(\.\d\d)?")
PHONE = re.compile(r"\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b|\+\d{1,3}[\s.-]\d[\d\s.-]{7,}")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
ADDRESS = re.compile(r"\b\d{1,5}\s+\w+(\s\w+)?\s+(St|Street|Ave|Avenue|Rd|Road|Blvd|Dr|Drive|Lane|Ln|Way|Suite)\b", re.I)


STOPWORDS = set("the and of to a in is for on with you your our we are this that by it be as at from or".split())


def english_ratio(text: str) -> float:
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in STOPWORDS for w in words) / max(len(words), 1)


def kfile_sources() -> set[str]:
    ids = set()
    for k in (3, 5, 7, 9, 11):
        ids |= {r["id"] for r in json.loads((KFILES / f"{k}_semantics.json").read_text())}
    return ids


def visible_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    lang = soup.html.get("lang", "") if soup.html else ""
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return " ".join(soup.get_text(" ").split()), lang


def candidate(record: dict) -> dict | None:
    html = record["html"]
    if not 3000 <= len(html) <= 15000:
        return None
    text, lang = visible_text(html)
    if lang and not lang.lower().startswith("en"):
        return None
    if len(text) < 800 or sum(c.isascii() for c in text) / len(text) < 0.97:
        return None
    flags = {name: bool(rx.search(text)) for name, rx in
             [("price", PRICE), ("phone", PHONE), ("email", EMAIL), ("address", ADDRESS)]}
    return {"id": record["doc_id"], "url": record["url"], "html_chars": len(html),
            "text_chars": len(text), **flags, "html": html}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    excluded = kfile_sources()
    seen_domains = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with args.out.open("w") as out:
        for chunk in args.chunks:
            for line in (CORPUS / f"chunk_{chunk:06d}.jsonl").open():
                record = json.loads(line)
                if record["doc_id"] in excluded:
                    continue
                domain = urlparse(record["url"]).netloc.lower().removeprefix("www.")
                if domain in seen_domains:
                    continue
                cand = candidate(record)
                if cand is None:
                    continue
                seen_domains.add(domain)
                out.write(json.dumps(cand) + "\n")
                kept += 1
            print(f"chunk {chunk}: {kept} candidates so far", flush=True)


if __name__ == "__main__":
    main()
