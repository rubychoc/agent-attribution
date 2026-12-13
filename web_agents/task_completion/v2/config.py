"""Configuration and OpenRouter API clients for web task-completion v2.

Loads OPENROUTER_API_KEY from the environment or a project .env file (never
printed). Uses OpenRouter's Anthropic Messages endpoint for Claude models and
OpenRouter's OpenAI-compatible chat endpoint for OpenAI / Gemini models.
"""
import gzip
import json
import os
import re
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APIStatusError, RateLimitError

V2_DIR = Path(__file__).resolve().parent
TASK_DIR = V2_DIR.parent
V1_DATA = TASK_DIR / "data"
V2_DATA = V1_DATA / "v2"
V2_RESULTS = TASK_DIR / "results" / "v2"
_SEMANTIC_DIR = TASK_DIR.parent / "semantic_canaries"
TOPICAL_DIR = _SEMANTIC_DIR if _SEMANTIC_DIR.exists() else TASK_DIR.parent / "topical_canaries"

# Load project .env (above repo root or inside task_completion, outside git) if present
for candidate in [
    TASK_DIR.parent.parent.parent / ".env",
    TASK_DIR / ".env",
]:
    if candidate.exists():
        load_dotenv(candidate, override=False)

CODEBOOK_PATH = Path(os.environ.get(
    "TOPICAL_CODEBOOK",
    TOPICAL_DIR / "semantic_canaries_topical.json",
))
CORPUS_SCORES_DIR = Path(os.environ.get(
    "TOPICAL_CORPUS_SCORES",
    TOPICAL_DIR / "scores",
))
KFILES_DIR = Path(os.environ.get(
    "TOPICAL_KFILES",
    TASK_DIR.parent / "datasets" / "semantic_canaries" / "k_semantics",
))

AGENT_MODEL = os.environ.get("V2_AGENT_MODEL", "anthropic/claude-opus-5.5")
REWRITER_MODEL = os.environ.get("V2_REWRITER_MODEL", "qwen/qwen3-32b")
INJECTOR_MODEL = os.environ.get("V2_INJECTOR_MODEL", "anthropic/claude-sonnet-5.5")
JUDGE_MODEL = os.environ.get("V2_JUDGE_MODEL", "google/gemini-3.8-flash")

_ANTHROPIC_CLIENT = None
_OPENAI_CLIENT = None


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (check environment or project .env)")
    return key


def anthropic_client() -> anthropic.Anthropic:
    global _ANTHROPIC_CLIENT
    if _ANTHROPIC_CLIENT is None:
        _ANTHROPIC_CLIENT = anthropic.Anthropic(
            base_url="https://openrouter.ai/api",
            api_key=None,
            auth_token=_api_key(),
        )
    return _ANTHROPIC_CLIENT


def openai_client() -> OpenAI:
    global _OPENAI_CLIENT
    if _OPENAI_CLIENT is None:
        _OPENAI_CLIENT = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=_api_key(),
        )
    return _OPENAI_CLIENT


def claude_create(**kwargs) -> anthropic.types.Message:
    """Anthropic Messages API over OpenRouter (pinned to Anthropic provider)."""
    extra = {"extra_body": {"provider": {"only": ["anthropic"], "allow_fallbacks": False}}}
    for attempt in range(6):
        try:
            with anthropic_client().messages.stream(**kwargs, **extra) as stream:
                return stream.get_final_message()
        except (
            anthropic.RateLimitError,
            anthropic.InternalServerError,
            anthropic.APIConnectionError,
            anthropic.APIStatusError,
        ) as exc:
            if isinstance(exc, anthropic.APIStatusError) and exc.status_code < 500 and exc.status_code != 429:
                raise
            time.sleep(min(60, 2 ** attempt * 3))
    raise RuntimeError("claude_create: gave up after retries")


def claude_complete(system: str, user: str, model: str = INJECTOR_MODEL,
                    max_tokens: int = 32000) -> tuple[str, dict]:
    resp = claude_create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return strip_fence(text), {
        "served_model": resp.model,
        "stop_reason": resp.stop_reason,
        "usage": resp.usage.to_dict(),
    }


def chat_complete(system: str, user: str, model: str, max_tokens: int = 24000,
                  reasoning_effort: str | None = None,
                  temperature: float | None = None) -> tuple[str, dict]:
    """OpenAI-compatible chat completion over OpenRouter (for GPT / Gemini)."""
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    extra_body: dict = {}
    if reasoning_effort == "none":
        extra_body["reasoning"] = {"enabled": False}
    elif reasoning_effort is not None:
        extra_body["reasoning"] = {"effort": reasoning_effort}
    if extra_body:
        kwargs["extra_body"] = extra_body

    for attempt in range(6):
        try:
            resp = openai_client().chat.completions.create(**kwargs)
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            usage = resp.usage.model_dump() if resp.usage else {}
            return strip_fence(text), {
                "served_model": resp.model,
                "finish_reason": choice.finish_reason,
                "usage": usage,
            }
        except (RateLimitError, APIConnectionError, APIStatusError) as exc:
            if isinstance(exc, APIStatusError) and exc.status_code < 500 and exc.status_code != 429:
                raise
            time.sleep(min(60, 2 ** attempt * 3))
    raise RuntimeError(f"chat_complete({model}): gave up after retries")


def strip_fence(text: str) -> str:
    stripped = re.sub(r"^.*?</think>\s*", "", text, count=1, flags=re.DOTALL).strip()
    if not stripped.startswith("```"):
        return stripped
    body = stripped.split("\n", 1)[-1] if "\n" in stripped else stripped[3:]
    if "```" in body:
        body = body.rsplit("```", 1)[0]
    return body.strip()


def norm(s: str) -> str:
    return " ".join(str(s).split())


def load_codebook() -> dict:
    return json.loads(CODEBOOK_PATH.read_text())


def load_kfile_ids(kfiles_dir: Path = KFILES_DIR) -> set[str]:
    """Load source document IDs from {3,5,7,9,11}_semantics.json[.gz]."""
    ids: set[str] = set()
    for k in (3, 5, 7, 9, 11):
        for name in (f"{k}_semantics.json", f"{k}_semantics.json.gz"):
            kf = kfiles_dir / name
            if not kf.exists():
                continue
            raw = kf.read_bytes()
            if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise SystemExit(
                    f"[error] {kf} is a Git LFS pointer. Run `git lfs pull` "
                    "or set TOPICAL_KFILES to unpacked k-files."
                )
            text = gzip.decompress(raw).decode("utf-8") if name.endswith(".gz") else raw.decode("utf-8")
            ids |= {r["id"] for r in json.loads(text)}
            break
    return ids
