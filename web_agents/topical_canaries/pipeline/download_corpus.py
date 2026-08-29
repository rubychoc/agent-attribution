"""
Stream HTML documents from Common Crawl WARC files into a local corpus.

Usage:
    python download_corpus.py --target 200000 --workers 8

Writes to:
    $TOPICAL_CORPUS_DIR/chunk_NNNNNN.jsonl  (up to --chunk-size docs each)

Each line is a JSON record:
    {"doc_id": "doc_0000001", "url": "...", "warc": "...", "html": "..."}

Strategy:
  - Pick one or more CC-MAIN crawls (comma-separated --crawl)
  - Fetch each crawl's warc.paths.gz and pool the WARC segments
  - Stream WARCs in parallel (--workers) with warcio
  - Keep only response records with HTML content
  - Filter: English lang, 2k-200k chars, 5-200 extractable blocks
    (same eligibility as select_shared_set.py so --target = usable count)
  - Deduplicate by URL within a run
  - Stop when we have --target docs
"""

import argparse
import gzip
import io
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import paths

import requests

try:
    from warcio.archiveiterator import ArchiveIterator
except ImportError:
    print('ERROR: warcio not installed. pip install warcio', file=sys.stderr)
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from html_utils import parse_html, extract_blocks

try:
    from tqdm import tqdm
except ImportError:
    print('ERROR: tqdm not installed. pip install tqdm', file=sys.stderr)
    sys.exit(1)

# Eligibility filter applied at download time: any doc that passes here
# is guaranteed to pass select_shared_set.py, so --target docs downloaded
# = --n docs usable.
MIN_BLOCKS = 5
MAX_BLOCKS = 200

DATA_ROOT = paths.DATA_DIR
CORPUS_DIR = paths.CORPUS_DIR

CC_BASE = 'https://data.commoncrawl.org'
DEFAULT_CRAWL = 'CC-MAIN-2024-10'


def _get(url, stream=False, retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(url, stream=stream, timeout=60)
            r.raise_for_status()
            return r
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def list_warc_paths(crawl):
    url = f'{CC_BASE}/crawl-data/{crawl}/warc.paths.gz'
    print(f'Fetching WARC index: {url}')
    r = _get(url)
    with gzip.open(io.BytesIO(r.content), 'rt') as f:
        return [line.strip() for line in f if line.strip()]


_LANG_RE = re.compile(rb'<html[^>]*\blang\s*=\s*["\']?en', re.IGNORECASE)


def looks_english(html_bytes):
    head = html_bytes[:4096]
    if _LANG_RE.search(head):
        return True
    return False


def is_good_html(html_str):
    n = len(html_str)
    if n < 2000 or n > 200_000:
        return False
    if '<body' not in html_str.lower() and '<html' not in html_str.lower():
        return False
    # Structural eligibility: must yield 5-200 extractable blocks so the
    # k=5 semantic experiment has enough distinct blocks to inject into.
    try:
        soup = parse_html(html_str)
        n_blocks = len(extract_blocks(soup))
    except Exception:
        return False
    if n_blocks < MIN_BLOCKS or n_blocks > MAX_BLOCKS:
        return False
    return True


def collect_warc_docs(warc_url, per_warc_limit):
    """Return a list of (url, html_str) from a single WARC, up to per_warc_limit docs."""
    docs = []
    try:
        r = _get(warc_url, stream=True)
        for record in ArchiveIterator(r.raw):
            if record.rec_type != 'response':
                continue
            http_headers = record.http_headers
            if http_headers is None:
                continue
            ctype = http_headers.get_header('Content-Type', '') or ''
            if 'html' not in ctype.lower():
                continue
            url = record.rec_headers.get_header('WARC-Target-URI', '')
            raw = record.content_stream().read()
            if not looks_english(raw):
                continue
            try:
                html_str = raw.decode('utf-8', errors='replace')
            except Exception:
                continue
            if not is_good_html(html_str):
                continue
            docs.append((url, html_str))
            if len(docs) >= per_warc_limit:
                break
    except Exception as e:
        tqdm.write(f'  WARC error ({warc_url}): {e}')
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crawl', default=DEFAULT_CRAWL,
                    help='Comma-separated CC-MAIN crawl IDs')
    ap.add_argument('--target', type=int, default=200000,
                    help='Total documents to collect')
    ap.add_argument('--per-warc', type=int, default=500,
                    help='Max documents to keep per WARC segment')
    ap.add_argument('--workers', type=int, default=64,
                    help='Number of parallel WARC streaming workers')
    ap.add_argument('--chunk-size', type=int, default=10000,
                    help='Max documents per output file')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true',
                    help='Continue from existing corpus chunks')
    args = ap.parse_args()

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    existing_chunks = sorted(CORPUS_DIR.glob('chunk_*.jsonl'))
    existing = 0
    if args.resume and existing_chunks:
        for c in existing_chunks:
            with open(c) as fh:
                existing += sum(1 for _ in fh)
        print(f'Resuming: {existing} docs across {len(existing_chunks)} existing chunks')
    elif existing_chunks and not args.resume:
        print(
            f'ERROR: {len(existing_chunks)} chunk file(s) already exist in {CORPUS_DIR}.\n'
            f'Use --resume to continue, or delete them to start fresh.',
            file=sys.stderr,
        )
        sys.exit(1)

    if existing >= args.target:
        print(f'Already have {existing} >= {args.target}, nothing to do')
        return

    # Determine which chunk file to write into next
    if existing % args.chunk_size == 0:
        chunk_idx = existing // args.chunk_size
        docs_in_chunk = 0
    else:
        chunk_idx = existing // args.chunk_size
        docs_in_chunk = existing % args.chunk_size

    # Collect WARC paths from all requested crawls
    crawls = [c.strip() for c in args.crawl.split(',') if c.strip()]
    all_warc_paths = []
    for crawl in crawls:
        paths = list_warc_paths(crawl)
        print(f'Crawl {crawl}: {len(paths)} WARC segments')
        all_warc_paths.extend(paths)

    rng = random.Random(args.seed)
    rng.shuffle(all_warc_paths)

    written = existing
    seen_urls: set = set()

    def open_chunk(idx, offset):
        path = CORPUS_DIR / f'chunk_{idx:06d}.jsonl'
        mode = 'a' if offset > 0 and path.exists() else 'w'
        return open(path, mode), path

    fout, fout_path = open_chunk(chunk_idx, docs_in_chunk)

    warc_iter = iter(all_warc_paths)
    in_flight = {}

    def submit_next(executor):
        try:
            p = next(warc_iter)
            f = executor.submit(collect_warc_docs, f'{CC_BASE}/{p}', args.per_warc)
            in_flight[f] = p
            return True
        except StopIteration:
            return False

    pbar = tqdm(total=args.target, initial=existing, unit='doc', desc='Collecting',
                dynamic_ncols=True)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            # Pre-fill the worker pool
            for _ in range(args.workers * 2):
                if not submit_next(executor):
                    break

            while in_flight and written < args.target:
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for f in list(done):
                    warc_path = in_flight.pop(f)
                    docs = f.result()
                    new_docs = 0
                    for url, html_str in docs:
                        if written >= args.target:
                            break
                        if url in seen_urls:
                            continue
                        seen_urls.add(url)
                        # Roll over to the next chunk file if needed
                        if docs_in_chunk >= args.chunk_size:
                            fout.close()
                            chunk_idx += 1
                            docs_in_chunk = 0
                            fout, fout_path = open_chunk(chunk_idx, 0)
                        doc_id = f'doc_{written:07d}'
                        rec = {'doc_id': doc_id, 'url': url,
                               'warc': warc_path, 'html': html_str}
                        fout.write(json.dumps(rec) + '\n')
                        fout.flush()
                        written += 1
                        docs_in_chunk += 1
                        new_docs += 1
                        pbar.update(1)
                    pbar.set_postfix(chunk=f'chunk_{chunk_idx:06d}', warc_docs=new_docs,
                                     in_flight=len(in_flight))
                    if written < args.target:
                        submit_next(executor)

            for f in in_flight:
                f.cancel()
    finally:
        pbar.close()
        fout.close()

    tqdm.write(f'Done. Wrote {written} docs across {chunk_idx + 1} chunk file(s) in {CORPUS_DIR}')


if __name__ == '__main__':
    main()
