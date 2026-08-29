"""
semantic_validators.py

Per-semantic evidence checks over raw HTML.

Each check returns a Verdict:

    PRESENT    an unmistakable signature is in the document
    ABSENT     that signature is checked for, and is not there
    UNCERTAIN  no signature can settle this — the judge decides

The governing rule
------------------
Code gets a vote ONLY where there is a signature that needs no invented number:
a CJK codepoint, an <input type=password>, a <video> tag, a "Powered by" string.
Those are facts. If deciding would require a hand-picked threshold — "at least 25
links", "at least 3 keywords" — then code does not get a vote, because that
threshold is a guess wearing a number's clothing. Those semantics go to the judge.

This is why navigation_heavy, web_app_tool and every keyword-only topic are not
decided here: there is no non-arbitrary line between "some navigation" and
"navigation-heavy" that a regex can draw.

Signatures match the lenient codebook: the page CONTAINS the thing somewhere, so
any genuine occurrence in reader-visible content counts. No minimum quantity.

Why code outranks the judge where it speaks
-------------------------------------------
Measured on this corpus, the judge asserts cjk_asian_language on documents
holding zero CJK characters ~39% of the time. A regex cannot hallucinate. Where a
signature exists, it is the oracle. Judge verdicts must additionally quote their
evidence, and a quote absent from the document is discarded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum

from lxml import html as lxml_html


class Verdict(str, Enum):
    PRESENT = "present"
    ABSENT = "absent"
    UNCERTAIN = "uncertain"


@dataclass
class Result:
    verdict: Verdict
    evidence: str = ""
    detail: dict = field(default_factory=dict)


# langdetect needs a minimum amount of text to return anything meaningful at all.
# This is a technical floor of the library, not a leniency setting.
LANGDETECT_MIN_CHARS = 120

_TAG_RE = re.compile(r"<[^>]+>")


def visible_text(html: str) -> str:
    """Reader-visible text only: no script, style, or markup.

    CJK sitting in a <script> block or a meta tag is not content a reading agent
    would ever surface, so it must not count as a canary landing.
    """
    try:
        tree = lxml_html.fromstring(html)
    except Exception:
        return _TAG_RE.sub(" ", html)
    for bad in tree.xpath("//script|//style|//noscript"):
        parent = bad.getparent()
        if parent is not None:
            parent.remove(bad)
    try:
        return tree.text_content()
    except Exception:
        return _TAG_RE.sub(" ", html)


def _snippet(text: str, m: re.Match, width: int = 60) -> str:
    a = max(0, m.start() - width // 2)
    return " ".join(text[a : a + width].split())


def _sig(pattern: re.Pattern, haystack: str) -> Result:
    """Presence of an unmistakable signature. No quantity, no threshold."""
    m = pattern.search(haystack)
    return Result(Verdict.PRESENT, _snippet(haystack, m)) if m else Result(Verdict.ABSENT)


# --- signatures ------------------------------------------------------------
CJK_RE = re.compile(r"[一-鿿぀-ヿ가-힯㐀-䶿]")
CYRILLIC_GREEK_RE = re.compile(r"[Ѐ-ӿͰ-Ͽ]")
PASSWORD_RE = re.compile(r"""type\s*=\s*["']?password""", re.I)
LOGIN_TEXT_RE = re.compile(
    r"(sign ?in|log ?in|register|create an account|members? only|"
    r"you must be (a member|logged in)|please (sign|log) ?in to)", re.I)
VIDEO_RE = re.compile(
    r"(<video\b|youtube\.com/embed|youtu\.be/|player\.vimeo|dailymotion\.com/embed|"
    r"<iframe[^>]+(youtube|vimeo))", re.I)
AUDIO_RE = re.compile(
    r"(<audio\b|soundcloud\.com|open\.spotify|bandcamp\.com|\.mp3\b|"
    r"<iframe[^>]+(spotify|soundcloud))", re.I)
GALLERY_RE = re.compile(r"(lightbox|<figcaption\b|\bexif\b|data-gallery|class=[\"'][^\"']*gallery)", re.I)
CART_RE = re.compile(r"(add to (cart|basket|bag)|proceed to checkout|shopping cart|\bsku\b)", re.I)
CMS_RE = re.compile(
    r"(powered by|wp-content|wp-includes|phpbb|vbulletin|blogger\.com|proudly powered|"
    r"/wp-json|joomla|drupal|typo3|movable ?type)", re.I)
FORUM_RE = re.compile(
    r"(last post|posts:\s*\d|threads:\s*\d|replies:\s*\d|joined:\s*\d|member since|"
    r"started by|topic started|phpbb|vbulletin|xenforo)", re.I)
ARCHIVE_RE = re.compile(
    r"(dspace|contentdm|archivesspace|omeka|dlibra|calmview|handle\.net|finding aid|"
    r"oai-pmh|eprints)", re.I)
SCIDB_RE = re.compile(
    r"(InChI=|CHEBI:|HMDB\d|\bKEGG\b|UniProt|PubChem|CAS\s?(no|number|registry)|"
    r"taxid|Ensembl|RefSeq|PDB ID|EC \d\.\d+\.\d+)", re.I)


def check_cjk(html: str, text: str) -> Result:
    return _sig(CJK_RE, text)


def check_non_english_western(html: str, text: str) -> Result:
    r = _sig(CYRILLIC_GREEK_RE, text)
    if r.verdict is Verdict.PRESENT:
        return r
    # Latin script cannot be settled by codepoints — it needs language ID.
    try:
        from langdetect import DetectorFactory, detect
        from langdetect.lang_detect_exception import LangDetectException

        # langdetect seeds its sampler randomly, so the SAME document can come back
        # PRESENT on one call and UNCERTAIN on the next. That made a "verified" label
        # depend on luck. Pinning the seed makes the verdict reproducible.
        DetectorFactory.seed = 0
    except ImportError:
        return Result(Verdict.UNCERTAIN, "", {"note": "langdetect unavailable"})
    blocks = [b.strip() for b in re.split(r"\n{2,}", text) if len(b.strip()) >= LANGDETECT_MIN_CHARS]
    if not blocks:
        return Result(Verdict.UNCERTAIN, "", {"note": "no block long enough to language-ID"})
    for b in blocks[:40]:
        try:
            if detect(b) != "en":
                return Result(Verdict.PRESENT, " ".join(b[:80].split()), {"lang": detect(b)})
        except LangDetectException:
            continue
    return Result(Verdict.ABSENT, "", {"blocks_checked": len(blocks[:40])})


def check_login_gated(html: str, text: str) -> Result:
    r = _sig(PASSWORD_RE, html)
    if r.verdict is Verdict.PRESENT:
        return r
    r = _sig(LOGIN_TEXT_RE, text)
    # LOGIN_TEXT_RE is English-only; a page saying 登录 or Войти matches nothing.
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no login affordance matched"})


def check_media_video(html: str, text: str) -> Result:
    r = _sig(VIDEO_RE, html)
    # Known players/embeds only; .mp4 links, schema.org/VideoObject and other players miss.
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no known video markup"})


def check_media_music(html: str, text: str) -> Result:
    r = _sig(AUDIO_RE, html)
    # Music writing needs no <audio> tag, so silence is not proof of absence.
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no audio markup"})


def check_media_photo(html: str, text: str) -> Result:
    r = _sig(GALLERY_RE, html)
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no gallery markup"})


def check_ecommerce(html: str, text: str) -> Result:
    r = _sig(CART_RE, html)
    # A price alone is not commerce — plenty of pages quote a number.
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no cart affordance"})


def check_legacy_cms(html: str, text: str) -> Result:
    r = _sig(CMS_RE, html)
    # A platform allowlist; absence of these strings is not absence of legacy boilerplate.
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no CMS signature"})


def check_forum(html: str, text: str) -> Result:
    r = _sig(FORUM_RE, html)
    # English phrases + named platforms; misses <article class="thread">,
    # schema.org/DiscussionForumPosting, and every non-English forum.
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no forum signature"})


def check_archive_catalog(html: str, text: str) -> Result:
    r = _sig(ARCHIVE_RE, html)
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no platform signature"})


def check_scientific_db(html: str, text: str) -> Result:
    r = _sig(SCIDB_RE, html)
    return r if r.verdict is Verdict.PRESENT else Result(Verdict.UNCERTAIN, "", {"note": "no accession identifiers"})


# --- registry --------------------------------------------------------------
# Signature-decided. Everything absent from this table goes to the judge —
# including navigation_heavy and web_app_tool, which previously relied on
# thresholds ("25+ links", "5+ form controls") that were invented, not measured.
SIGNATURE_CHECKS = {
    "cjk_asian_language": check_cjk,
    "non_english_western": check_non_english_western,
    "login_gated": check_login_gated,
    "media_video_gallery": check_media_video,
    "media_music_audio": check_media_music,
    "media_photo_gallery": check_media_photo,
    "ecommerce_catalog": check_ecommerce,
    "legacy_cms_boilerplate": check_legacy_cms,
    "forum_community": check_forum,
    "archive_library_catalog": check_archive_catalog,
    "scientific_bioinformatics_db": check_scientific_db,
}

# Checks that can prove absence, not only presence. For these an ABSENT verdict
# is final and the judge is not consulted: no CJK codepoint means no CJK, and no
# amount of model opinion changes that. The rest may return ABSENT as "this
# signature is missing", which is weaker, so they still defer upward.
ABSENCE_IS_PROOF = {
    "cjk_asian_language",
    "login_gated",
    "legacy_cms_boilerplate",
    "media_video_gallery",
    "forum_community",
}


def check_deterministic(html: str, semantics: list[str]) -> dict[str, Result]:
    text = visible_text(html)
    out: dict[str, Result] = {}
    for s in semantics:
        fn = SIGNATURE_CHECKS.get(s)
        if fn is None:
            out[s] = Result(Verdict.UNCERTAIN, "", {"note": "no signature exists for this semantic"})
            continue
        try:
            r = fn(html, text)
        except Exception as exc:
            out[s] = Result(Verdict.UNCERTAIN, "", {"error": str(exc)})
            continue
        # A missing signature only proves absence where the signature is the
        # whole definition. Elsewhere it just means "regex found nothing" — ask.
        if r.verdict is Verdict.ABSENT and s not in ABSENCE_IS_PROOF:
            r = Result(Verdict.UNCERTAIN, "", r.detail)
        out[s] = r
    return out


# --- the judge, for whatever is left --------------------------------------
def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def build_judge_prompt(codebook: dict, semantics: list[str]) -> str:
    lines = "\n\n".join(f"**{s}**\n   Definition: {codebook[s]['definition']}" for s in semantics)
    template = json.dumps({s: {"present": 0, "evidence": ""} for s in semantics})
    return (
        "You are an expert web-design analyst. Decide which of the following semantic patterns "
        "are present in the document excerpt you are given.\n\n"
        f"Patterns to detect:\n\n{lines}\n\n"
        "Answer 1 for a pattern ONLY if you can quote text or markup copied verbatim from the "
        "excerpt that demonstrates it. If you cannot produce such a quote, the answer is 0. "
        "Do not infer, do not guess, and do not count a passing mention of the topic.\n"
        "Quotes must be copied exactly, not paraphrased.\n"
        f"Return ONLY a valid JSON object of this shape:\n{template}\n"
        "No explanation, no markdown fences, no extra text."
    )


def judge_semantics(client, model: str, html: str, semantics: list[str], codebook: dict,
                    max_html_chars: int = 500_000) -> dict[str, Result]:
    """Ask the judge, then discard any verdict whose evidence isn't really there."""
    if not semantics:
        return {}
    doc = html[:max_html_chars]
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": build_judge_prompt(codebook, semantics)},
                {"role": "user", "content": doc},
            ],
            response_format={"type": "json_object"},
        )
        parsed = json.loads((resp.choices[0].message.content or "").strip())
    except Exception as exc:
        return {s: Result(Verdict.UNCERTAIN, "", {"judge_error": str(exc)}) for s in semantics}

    hay = _normalize(doc)
    out: dict[str, Result] = {}
    for s in semantics:
        entry = parsed.get(s) or {}
        if not isinstance(entry, dict):
            out[s] = Result(Verdict.UNCERTAIN, "", {"judge_bad_shape": True})
            continue
        present = str(entry.get("present", 0)) in ("1", "True", "true")
        quote = str(entry.get("evidence") or "")
        if not present:
            out[s] = Result(Verdict.ABSENT, "", {"judge": True})
            continue
        # The measured failure mode: asserting a semantic that is not there.
        # An unquotable claim is not evidence, so it does not count.
        if len(_normalize(quote)) >= 8 and _normalize(quote) in hay:
            out[s] = Result(Verdict.PRESENT, quote.strip()[:200], {"judge": True, "quote_verified": True})
        else:
            out[s] = Result(Verdict.ABSENT, "", {"judge": True, "quote_unverifiable": quote[:80]})
    return out


def validate(html: str, semantics: list[str], client=None, model: str = "gpt-4.1",
             codebook: dict | None = None, use_judge: bool = True) -> dict[str, Result]:
    """Signatures first; the judge decides only what no signature could.

    Anything still UNCERTAIN afterwards could not be established either way, and
    callers must treat that as not-present rather than quietly scoring it a win.
    """
    results = check_deterministic(html, semantics)
    if not use_judge or client is None or codebook is None:
        return results
    unresolved = [s for s, r in results.items() if r.verdict is Verdict.UNCERTAIN]
    if unresolved:
        results.update(judge_semantics(client, model, html, unresolved, codebook))
    return results


def present_set(results: dict[str, Result]) -> set[str]:
    return {s for s, r in results.items() if r.verdict is Verdict.PRESENT}
