"""Filesystem roots for the topical pipeline.

Every path the pipeline reads or writes is resolved here, for two reasons.

RELOCATION. These scripts were written in `web_agents/semantic_canaries/`, where
`__file__.parent.parent` happened to be `web_agents/`. Living one level deeper
now, each of those walks would land on `topical_canaries/` and quietly read the
wrong tree -- or create it. Resolving once, from this file's own position, means
moving the folder again is a one-line change rather than twenty.

SITE PATHS. The defaults below are repo-relative or plain model names; nothing
points into a particular cluster. Where a run genuinely needs data that is too
large to ship, the environment variable names it:

    TOPICAL_DATA_DIR     dataset root            (default: web_agents/datasets)
    TOPICAL_CORPUS_DIR   Common Crawl corpus     (default: <data>/corpus)
    TOPICAL_MODEL_DIR    detector checkpoint dir (shared with ../labels.py)
    VERIFIER_MODEL       second-opinion judge    (default: gemma-4-31B-it)

`VERIFIER_MODEL` has no site path as its default: pass a local checkout or a
hub id. It is deliberately named rather than silently substituted, because the
judge's identity determines which labels survive verification -- swapping it
changes the ground truth, not just the runtime.
"""
import os
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
SECTION_DIR = PIPELINE_DIR.parent            # web_agents/topical_canaries
WEB_AGENTS_DIR = SECTION_DIR.parent          # web_agents
REPO_ROOT = WEB_AGENTS_DIR.parent            # repository root


def _env_path(var: str, default: Path) -> Path:
    return Path(os.environ[var]) if os.environ.get(var) else default


DATA_DIR = _env_path("TOPICAL_DATA_DIR", WEB_AGENTS_DIR / "datasets")
CORPUS_DIR = _env_path("TOPICAL_CORPUS_DIR", DATA_DIR / "corpus")
MODEL_DIR = _env_path(
    "TOPICAL_MODEL_DIR", REPO_ROOT / "models" / "modernBERT_topical_chunks_verified"
)

# Codebook ships with the section; labels.py owns the ORDER (see semantics.py).
CODEBOOK = SECTION_DIR / "semantic_canaries_topical.json"

TRAIN_DIR = DATA_DIR / "modernBERT_training_data_topical"
TEST_DIR = DATA_DIR / "modernBERT_testing_data_topical"
TEST_VERIFIED_DIR = DATA_DIR / "modernBERT_testing_data_topical_verified"
CHUNK_DIR = DATA_DIR / "modernBERT_training_data_topical_chunks"

VERIFIER_MODEL = os.environ.get("VERIFIER_MODEL", "gemma-4-31B-it")
