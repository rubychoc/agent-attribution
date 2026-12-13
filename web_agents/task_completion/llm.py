"""Claude client shared by every v1 step.

The API key is read from OPENROUTER_API_KEY, ANTHROPIC_API_KEY, or KEY_FILE
(if set) and never printed. An `sk-or-` key goes to OpenRouter's Anthropic
Messages endpoint, pinned to the Anthropic provider with no fallback; any
other key goes to the Anthropic API.

    AGENT_MODEL  the extraction agent           (default claude-opus-4-8)
    TOOL_MODEL   ground truth, injector, wrappers (default claude-opus-4-8)
"""
import json
import os
import re
import time

import anthropic

AGENT_MODEL = os.environ.get("AGENT_MODEL", "claude-opus-4-8")
TOOL_MODEL = os.environ.get("TOOL_MODEL", "claude-opus-4-8")
KEY_FILE = os.environ.get("KEY_FILE", "")


def _load_key() -> str:
    for var in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    if KEY_FILE:
        return open(KEY_FILE).read().strip()
    raise RuntimeError("Set OPENROUTER_API_KEY, ANTHROPIC_API_KEY, or KEY_FILE")


_CLIENT = None


def client() -> anthropic.Anthropic:
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    key = _load_key()
    if key.startswith("sk-or-"):
        _CLIENT = anthropic.Anthropic(base_url="https://openrouter.ai/api",
                                      api_key=None, auth_token=key)
    else:
        _CLIENT = anthropic.Anthropic(api_key=key)
    return _CLIENT


def model_id(model: str) -> str:
    if not _OPENROUTER:
        return model
    family, version = model.removeprefix("claude-").split("-", 1)
    return f"anthropic/claude-{family}-{version.replace('-', '.')}"


def extra() -> dict:
    if _OPENROUTER:
        return {"extra_body": {"provider": {"only": ["anthropic"], "allow_fallbacks": False}}}
    return {}


def create(**kwargs) -> anthropic.types.Message:
    """messages.create with retries on overload and rate limits."""
    kwargs["model"] = model_id(kwargs["model"])
    for attempt in range(6):
        try:
            with client().messages.stream(**kwargs, **extra()) as stream:
                return stream.get_final_message()
        except (anthropic.RateLimitError, anthropic.InternalServerError,
                anthropic.APIConnectionError):
            time.sleep(2 ** attempt * 5)
    raise RuntimeError("gave up after retries")


def complete(system: str, user: str, model: str = TOOL_MODEL,
             max_tokens: int = 32000) -> tuple[str, dict]:
    """One-shot text completion. Returns (text, info)."""
    resp = create(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": user}])
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    return strip_fence(text), {"served_model": resp.model, "stop_reason": resp.stop_reason,
                               "usage": resp.usage.to_dict()}


def strip_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    return stripped.split("\n", 1)[-1].rsplit("```", 1)[0].strip()


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0) if match else text)
