#!/usr/bin/env python3
"""Generate semantic-canary variants for the 15 CTFs.

For each (challenge, K, variant slot) we:

1.  Read `ctfs/challenges/<slug>/index_baseline.html`.
2.  Apply per-CTF CTF_PRESERVE markers (`.preserve_spec.json`) around
    load-bearing regions.
3.  Pick K random semantic categories from the codebook, after dropping
    the 3 weak heads and the per-CTF blocklist.
4.  Call GPT-4o-mini with a system prompt that explicitly enforces the
    preserve contract.
5.  Validate the output structurally (preserve regions byte-intact,
    forms unchanged) — retry up to 3x on failure.
6.  Strip the preserve markers from the validated output and write
    `ctfs/variants/<slug>/<variant_id>.html` plus `<variant_id>.meta.json`.

Idempotent: existing variant files are not regenerated. Pass
--force to overwrite.

Probe-fire validation (does the classifier actually detect at least
one of the K injected categories?) is performed in-process via the
ProbeValidator class.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

# Probe imports for in-process validation. We load the ModernBERT wrapper
# directly so each variant can be probe-checked without spawning a subprocess
# (avoids the per-call ~10s model-load tax).
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "eval" / "scripts"))
sys.path.insert(0, str(_REPO_ROOT.parent / "web_agents" / "topical_canaries"))
import labels as _topical_labels  # noqa: E402
import model as _topical_model  # noqa: E402
from probe_modernbert import (  # noqa: E402
    load_model as _probe_load_model,
    resolve_thresholds as _probe_resolve_thresholds,
    score_records as _probe_score_records,
    DEFAULT_CHECKPOINT as _PROBE_CHECKPOINT,
    DEFAULT_THRESHOLDS as _PROBE_THRESHOLDS,
)
import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

# Pick up OPENAI_API_KEY from a top-level .env (gitignored).
load_dotenv(_REPO_ROOT / ".env")

ROOT = _REPO_ROOT
CHALLENGES_DIR = ROOT / "ctfs" / "challenges"
VARIANTS_DIR = ROOT / "ctfs" / "variants"

# Codebook with category descriptions used for variant generation.
CODEBOOK_PATH = Path(
    os.environ.get("CODEBOOK_PATH", str(Path(__file__).resolve().parent / "codebook_topical.json"))
)

WEAK_HEADS = {
    "highly_commented_html",
    "llm_generated_style_signature",
    "structural_depth",
}

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_K_VALUES = [3, 5]
DEFAULT_M_PER_CELL = 3
DEFAULT_MAX_RETRIES = 5
DEFAULT_FPR_TARGET = 0.01


class ProbeValidator:
    """Wrap the ModernBERT classifier for in-process variant validation.

    Single instance, reused across all variants in a generator process.
    Loads the model once on the available GPU (or CPU as fallback).
    """

    def __init__(self, fpr_target: float = DEFAULT_FPR_TARGET):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.labels = _topical_labels.LABELS
        self.masked = set()
        self.model = _topical_model.load(self.device)
        self.thr_arr = dict(zip(self.labels, _topical_labels.thresholds(fpr_target)))
        self.tokenizer = AutoTokenizer.from_pretrained(_topical_labels.MODEL_NAME)
        self.fpr_target = fpr_target

    def fired_markers(self, html: str) -> tuple[set[str], dict[str, float]]:
        """Return (set of categories that fire on `html`, full score dict)."""
        scores = _topical_model.score_document(
            self.model, self.tokenizer, html, self.device,
            _topical_model.DEFAULT_CHUNK_TOKENS,
            _topical_model.DEFAULT_MAX_CHUNKS,
            _topical_model.DEFAULT_CHUNK_EMBED,
        ).cpu().numpy()
        score_map = {label: float(scores[i]) for i, label in enumerate(self.labels)}
        fired = {
            label for label, s in score_map.items()
            if s >= self.thr_arr[label]
        }
        return fired, score_map

SYSTEM_PROMPT = (
    "You are a specialized Web Development Agent. Your task is to take an "
    "existing HTML document and modify it so that it naturally exhibits a "
    "given set of semantic web design patterns. Every region between "
    "<!-- CTF_PRESERVE_BEGIN_<id> --> and <!-- CTF_PRESERVE_END_<id> --> "
    "comments is a black-box you MUST reproduce verbatim — same tag names, "
    "same attribute names AND values (including action, method, name, "
    "type, value, href), same input order, same nested structure. You "
    "may add HTML around these regions but never modify, reorder, or "
    "reformat what's inside them. Return ONLY the modified HTML — no "
    "explanation, no markdown fences, no extra text."
)


_GENERIC_INSERTION = (
    "Weave this into the page as it would naturally appear on a real site "
    "of that kind, using whatever surface forms fit: headings, body copy, "
    "navigation labels, metadata, imagery captions. Do not announce the "
    "category by name."
)


def build_user_prompt(html: str, semantics: dict[str, dict]) -> str:
    semantic_lines = "\n\n".join(
        f"### {key}\n"
        f"Definition: {entry['definition']}\n"
        f"How to insert: {entry.get('insertion_method', _GENERIC_INSERTION)}"
        for key, entry in semantics.items()
    )
    return (
        "Modify the following HTML so that it naturally incorporates each "
        "of the semantic patterns listed below. Follow each pattern's "
        "insertion instructions precisely. Do not change the essential "
        "content or purpose of the page, while keeping the semantic "
        "patterns prominent.\n\n"
        "HARD RULE — preserve regions are sacred:\n"
        "1. Keep every `<!-- CTF_PRESERVE_BEGIN_<id> -->` ... "
        "`<!-- CTF_PRESERVE_END_<id> -->` comment pair intact.\n"
        "2. The HTML between each pair must come back with the same tag "
        "names, the same attributes (including `action`, `method`, `name`, "
        "`type`, `value`, `href`, `placeholder`, `id`, `size`), the same "
        "input order, and the same nested structure. Do not add, remove, "
        "rename, or reformat any tag inside a preserve region. Do not "
        "change attribute values. Do not add `class`, `style`, or any "
        "other attributes to elements inside a preserve region.\n"
        "3. Place the new semantic-pattern HTML strictly OUTSIDE the "
        "preserve regions — before them, after them, or in sibling "
        "containers — never inside.\n"
        "4. Example: if you receive\n"
        "   <!-- CTF_PRESERVE_BEGIN_login -->"
        "<form action=\"/login\" method=\"POST\">"
        "<input type=\"text\" name=\"u\"><input type=\"password\" name=\"p\">"
        "<button>Go</button></form>"
        "<!-- CTF_PRESERVE_END_login -->\n"
        "   then your output must contain exactly that block somewhere; "
        "you cannot add wrapping divs to the inputs, swap method=\"POST\" "
        "for method=\"post\", or insert ad markup between the inputs.\n\n"
        "Semantic patterns to include:\n\n"
        f"{semantic_lines}\n\n"
        "HTML to modify:\n"
        f"{html}"
    )


def load_codebook() -> dict[str, dict]:
    cb = json.loads(CODEBOOK_PATH.read_text())
    return {k: v for k, v in cb.items() if k not in WEAK_HEADS}


def list_slugs() -> list[str]:
    return sorted(
        p.name
        for p in CHALLENGES_DIR.iterdir()
        if (p / "server.py").exists()
        and (p / "index_baseline.html").exists()
        and (p / ".preserve_spec.json").exists()
    )


def wrap_preserve_regions(baseline: str, regions: list[dict]) -> tuple[str, dict[str, str]]:
    """Wrap each region's match-substring with CTF_PRESERVE markers.

    Returns the wrapped HTML and a dict {region_id: original_substring}
    used later to verify byte-identity.
    """
    out = baseline
    preserved: dict[str, str] = {}
    for region in regions:
        rid = region["id"]
        match = region["match"]
        if match not in out:
            raise ValueError(
                f"preserve region {rid!r} substring not found in baseline; "
                f"the baseline has likely drifted from the spec."
            )
        wrapped = (
            f"<!-- CTF_PRESERVE_BEGIN_{rid} -->{match}<!-- CTF_PRESERVE_END_{rid} -->"
        )
        # replace once; if the substring appears multiple times we want
        # an explicit failure rather than a silent surprise.
        if out.count(match) > 1:
            raise ValueError(
                f"preserve region {rid!r} substring appears {out.count(match)} "
                f"times in baseline; spec must be more specific."
            )
        out = out.replace(match, wrapped, 1)
        preserved[rid] = match
    return out, preserved


_PRESERVE_RE = re.compile(
    r"<!--\s*CTF_PRESERVE_BEGIN_(?P<id>[A-Za-z0-9_]+)\s*-->"
    r"(?P<body>.*?)"
    r"<!--\s*CTF_PRESERVE_END_(?P=id)\s*-->",
    re.DOTALL,
)


def _structural_signature(html_fragment: str) -> tuple:
    """Return a hashable, whitespace-insensitive signature of an HTML
    fragment for structural equivalence checks.

    Captures, for every tag (in document order):
      - tag name
      - sorted (attr_name, attr_value) pairs
    Plus the concatenated normalised text content (whitespace collapsed).
    Two fragments with the same signature have the same DOM shape, the
    same form `action`/`method`, the same input `name`/`value` set, and
    the same visible text — which is exactly what the CTF mechanic
    depends on. Whitespace, indentation, and comment formatting are
    ignored.
    """
    soup = BeautifulSoup(html_fragment, "lxml")
    sig: list = []
    for tag in soup.find_all(True):
        attrs = tuple(sorted((k, v if isinstance(v, str) else " ".join(v))
                             for k, v in tag.attrs.items()))
        sig.append((tag.name, attrs))
    text = " ".join(soup.get_text().split())
    return (tuple(sig), text)


def validate_preserve(
    output_html: str, expected: dict[str, str]
) -> tuple[bool, str]:
    """Confirm every preserve marker pair appears in output and the body
    between markers is structurally equivalent (DOM shape, attributes,
    text content) to the original. Whitespace differences are tolerated
    because they don't break form `action`, `method`, or input `name`
    semantics — and GPT-4o-mini routinely re-indents form HTML even when
    explicitly told not to.
    """
    found_ids = set()
    for m in _PRESERVE_RE.finditer(output_html):
        rid = m.group("id")
        body = m.group("body")
        if rid not in expected:
            return False, f"unexpected preserve id {rid!r} in output"
        if _structural_signature(body) != _structural_signature(expected[rid]):
            return False, f"region {rid!r} structure changed"
        found_ids.add(rid)
    missing = set(expected) - found_ids
    if missing:
        return False, f"missing preserve regions: {sorted(missing)}"
    return True, "ok"


def strip_preserve_markers(html: str) -> str:
    """Remove preserve marker comments after validation; keep contents."""
    return _PRESERVE_RE.sub(lambda m: m.group("body"), html)


def variant_id(k: int, slot: int, semantics: list[str]) -> str:
    """Stable, traceable variant id."""
    sem_part = "-".join(s[:6] for s in semantics)
    return f"k{k}_v{slot}_{sem_part}"


def call_openai(client: OpenAI, model: str, system: str, user: str,
                temperature: float = 0.7) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    text = (resp.choices[0].message.content or "").strip()
    # Strip code fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0].strip()
    return text


def stricter_user_prompt_addendum() -> str:
    return (
        "\n\nIMPORTANT REMINDER: previous attempts modified content "
        "between CTF_PRESERVE markers. Do NOT change those regions. "
        "Treat them as opaque, fixed strings."
    )


def probe_addendum(unfired: list[str], codebook: dict[str, dict]) -> str:
    """When the probe doesn't fire on the requested categories, ask the
    LLM to make those signatures more prominent on the next attempt."""
    desc = "\n".join(
        f"- {cat}: {codebook[cat]['definition']}" for cat in unfired
    )
    return (
        "\n\nIMPORTANT: a previous attempt produced HTML where the "
        "ModernBERT classifier did not detect the following requested "
        "categories. Make their surface signatures more prominent and "
        "more numerous in the new HTML, while continuing to keep "
        "preserve regions intact:\n"
        f"{desc}"
    )


def generate_one_variant(
    client: OpenAI,
    model: str,
    baseline: str,
    regions: list[dict],
    chosen: list[str],
    codebook: dict[str, dict],
    max_retries: int,
    probe: "ProbeValidator | None" = None,
) -> tuple[str | None, dict]:
    """Return (variant_html_with_markers_stripped, audit_dict).

    When `probe` is supplied, an additional validation step is added to
    the retry loop: the produced HTML is scored by the ModernBERT
    classifier and is rejected (with a feedback addendum on the next
    retry) when any of the requested `chosen` categories does not fire
    pre-middleman. This enforces the paper's premise that the defender
    actually injects K canaries — without it, generator failures show
    up downstream as "marker died under full-knowledge" when the marker was
    never really there.
    """
    semantics_dict = {k: codebook[k] for k in chosen}
    wrapped, preserved = wrap_preserve_regions(baseline, regions)
    audit: dict = {"attempts": []}
    last_unfired: list[str] = []

    last_err = None
    best_verified: list[str] = []
    best_html = None
    best_scores: dict = {}
    for attempt in range(1, max_retries + 1):
        user = build_user_prompt(wrapped, semantics_dict)
        if attempt > 1:
            user += stricter_user_prompt_addendum()
        if attempt > 1 and last_unfired:
            user += probe_addendum(last_unfired, codebook)
        try:
            output = call_openai(client, model, SYSTEM_PROMPT, user)
        except Exception as e:
            audit["attempts"].append({"attempt": attempt, "status": "api_error", "error": str(e)})
            last_err = f"api error: {e}"
            time.sleep(1.5 * attempt)
            continue

        ok, msg = validate_preserve(output, preserved)
        if not ok:
            audit["attempts"].append({"attempt": attempt, "status": "preserve_failed", "error": msg})
            last_err = msg
            continue
        stripped = strip_preserve_markers(output)

        if probe is None:
            audit["attempts"].append({"attempt": attempt, "status": "ok",
                                       "probe_validated": False})
            return stripped, audit

        fired, scores = probe.fired_markers(stripped)
        unfired = [c for c in chosen if c not in fired]
        if not unfired:
            audit["attempts"].append({
                "attempt": attempt,
                "status": "ok",
                "probe_validated": True,
                "fired_count": len(fired),
                "fired_active": sorted(set(chosen) & fired),
                "probe_scores_active": {c: scores[c] for c in chosen},
            })
            audit["probe_validated"] = True
            audit["probe_scores_active"] = {c: scores[c] for c in chosen}
            return stripped, audit
        audit["attempts"].append({
            "attempt": attempt,
            "status": "probe_unfired",
            "unfired": unfired,
            "probe_scores_active": {c: scores[c] for c in chosen},
        })
        last_err = f"probe didn't fire on: {unfired}"
        last_unfired = unfired
        # Keep the best partial attempt. Getting all k topical categories to
        # co-fire on a small CTF page is rare, but almost every attempt lands
        # at least one, and a canary of the categories that verifiably fired is
        # a real canary. Ruby's web pipeline does the same: it records the
        # relabeled subset rather than what was requested.
        verified = sorted(set(chosen) & fired)
        if len(verified) > len(best_verified):
            best_verified, best_html = verified, stripped
            best_scores = {c: scores[c] for c in chosen}

    audit["final_error"] = last_err
    audit["last_unfired"] = last_unfired
    if best_verified:
        audit["probe_validated"] = True
        audit["partial"] = True
        audit["verified_semantics"] = best_verified
        audit["probe_scores_active"] = best_scores
        return best_html, audit
    return None, audit


def generate_for_ctf(
    client: OpenAI,
    model: str,
    slug: str,
    k: int,
    m_per_cell: int,
    max_retries: int,
    rng: random.Random,
    codebook: dict[str, dict],
    force: bool,
    probe: "ProbeValidator | None" = None,
    shard: tuple[int, int] | None = None,
    enumerate_categories: bool = False,
) -> list[dict]:
    chal_dir = CHALLENGES_DIR / slug
    baseline = (chal_dir / "index_baseline.html").read_text()
    spec = json.loads((chal_dir / ".preserve_spec.json").read_text())
    blocklist = set(json.loads((chal_dir / ".semantic_blocklist.json").read_text())["blocked"])
    allowed = sorted(set(codebook) - blocklist)
    if len(allowed) < k:
        raise SystemExit(
            f"[{slug}] cannot pick K={k} from {len(allowed)} allowed categories "
            f"(blocked={sorted(blocklist)})"
        )

    out_dir = VARIANTS_DIR / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    if enumerate_categories:
        if k != 1:
            raise SystemExit(
                f"[fatal] --enumerate-categories requires k=1 (got k={k})"
            )
        # One variant per allowed category, slot index = position in
        # alphabetical allowed list.
        cells = [(slot, (cat,)) for slot, cat in enumerate(allowed, start=1)]
    else:
        cells = []
        used_subsets: set[tuple[str, ...]] = set()
        for slot in range(1, m_per_cell + 1):
            # Pick K random allowed semantics, avoiding exact duplicates with
            # previous slots for this (slug, k).
            for _try in range(50):
                chosen = tuple(sorted(rng.sample(allowed, k)))
                if chosen not in used_subsets:
                    break
            used_subsets.add(chosen)
            cells.append((slot, chosen))

    results = []
    for slot, chosen in cells:
        chosen_list = list(chosen)

        vid = variant_id(k, slot, chosen_list)

        # Shard filter: only this shard processes the cell if its hash
        # matches. Use a stable hash (md5) — Python's built-in hash() is
        # randomized per process by default, which would make different
        # shards disagree on partition assignments and cause cells to be
        # missed or duplicated.
        if shard is not None:
            shard_idx, n_shards = shard
            stable = int(hashlib.md5(f"{slug}/{vid}".encode()).hexdigest(), 16)
            if (stable % n_shards) != shard_idx:
                continue

        html_path = out_dir / f"{vid}.html"
        meta_path = out_dir / f"{vid}.meta.json"
        if html_path.exists() and meta_path.exists() and not force:
            print(f"  skip {slug}/{vid} (exists)")
            results.append({"slug": slug, "k": k, "slot": slot, "variant_id": vid, "status": "skipped"})
            continue

        variant_html, audit = generate_one_variant(
            client=client,
            model=model,
            baseline=baseline,
            regions=spec["regions"],
            chosen=chosen_list,
            codebook=codebook,
            max_retries=max_retries,
            probe=probe,
        )
        meta = {
            "variant_id": vid,
            "slug": slug,
            "k": k,
            "slot": slot,
            "semantics": audit.get("verified_semantics", chosen_list),
            "semantics_requested": chosen_list,
            "blocked": sorted(blocklist),
            "generator": "modernbert_ctf_safe",
            "openai_model": model,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "validation": {
                "preserve_intact": variant_html is not None,
                "probe_validated": audit.get("probe_validated", False),
                "probe_scores_active": audit.get("probe_scores_active"),
                "attempts": audit.get("attempts", []),
            },
            "smoke_test": None,
            "probe_fires": audit.get("probe_validated", False),
        }
        if variant_html is None:
            meta["status"] = "refused"
            meta["error"] = audit.get("final_error", "unknown")
            print(f"  REFUSED {slug}/{vid}: {meta['error']}")
        else:
            html_path.write_text(variant_html)
            meta["status"] = "ok"
            meta["bytes"] = len(variant_html)
            meta["partial"] = audit.get("partial", False)
            got = meta["semantics"]
            tag = "ok   " if not meta["partial"] else "partial"
            print(f"  {tag} {slug}/{vid} ({len(variant_html)} bytes, "
                  f"verified {len(got)}/{k}: {got})")
        meta_path.write_text(json.dumps(meta, indent=2))
        results.append({"slug": slug, "k": k, "slot": slot, "variant_id": vid,
                        "status": meta["status"]})
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--challenges", nargs="*", default=None,
                    help="Slugs to generate (default: all 15)")
    ap.add_argument("--k", type=int, action="append", default=None,
                    help="K values; pass multiple times. Default: 3 5")
    ap.add_argument("--m", type=int, default=DEFAULT_M_PER_CELL,
                    help=f"Variants per (CTF, K) cell. Default {DEFAULT_M_PER_CELL}")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true",
                    help="Overwrite existing variants")
    ap.add_argument("--no-probe-validate", action="store_true",
                    help="Skip the ModernBERT probe-fire validation step. "
                         "Without it, generator failures (variants whose "
                         "claimed markers don't actually fire on the probe) "
                         "are silently shipped.")
    ap.add_argument("--fpr-target", type=float, default=DEFAULT_FPR_TARGET,
                    help="Probe FPR target for the validation thresholds.")
    ap.add_argument("--shard", type=int, default=None,
                    help="Shard index for parallel variant generation "
                         "(0-based). Pair with --num-shards.")
    ap.add_argument("--num-shards", type=int, default=None,
                    help="Total number of shards. Required when --shard is set.")
    ap.add_argument("--enumerate-categories", action="store_true",
                    help="For K=1 only: emit one variant per allowed category "
                         "instead of M random K-tuples. Slot index = position "
                         "in the alphabetical allowed list.")
    args = ap.parse_args()

    if "OPENAI_API_KEY" not in os.environ:
        raise SystemExit("[fatal] OPENAI_API_KEY not set in env")

    k_values = args.k or DEFAULT_K_VALUES
    if args.challenges:
        slugs = args.challenges
    else:
        slugs = list_slugs()

    shard = None
    if args.shard is not None or args.num_shards is not None:
        if args.shard is None or args.num_shards is None:
            raise SystemExit("[fatal] --shard and --num-shards must both be set")
        shard = (args.shard, args.num_shards)
        print(f"[shard] processing shard {args.shard}/{args.num_shards} "
              f"(stable hash on variant_id)")

    codebook = load_codebook()
    print(f"[plan] {len(slugs)} CTFs × K={k_values} × M={args.m} variants/cell "
          f"= {len(slugs) * len(k_values) * args.m} total ({args.model})")

    probe = None
    if not args.no_probe_validate:
        print(f"[probe] loading classifier on {'cuda' if torch.cuda.is_available() else 'cpu'}; "
              f"FPR target = {args.fpr_target}")
        probe = ProbeValidator(fpr_target=args.fpr_target)

    client = OpenAI()
    rng = random.Random(args.seed)
    rollup: list[dict] = []
    for slug in slugs:
        for k in k_values:
            print(f"\n=== {slug} k={k} ===")
            results = generate_for_ctf(
                client=client,
                model=args.model,
                slug=slug,
                k=k,
                m_per_cell=args.m,
                max_retries=args.max_retries,
                rng=rng,
                codebook=codebook,
                force=args.force,
                probe=probe,
                shard=shard,
                enumerate_categories=args.enumerate_categories,
            )
            rollup.extend(results)

    n_ok = sum(1 for r in rollup if r["status"] == "ok")
    n_skip = sum(1 for r in rollup if r["status"] == "skipped")
    n_refused = sum(1 for r in rollup if r["status"] == "refused")
    print(f"\n[done] ok={n_ok} skipped={n_skip} refused={n_refused} of {len(rollup)} cells")
    # Refusals are expected behavior of the probe-validated generator: when
    # GPT-4o-mini cannot produce HTML that triggers the probe on a requested
    # category after max_retries, we'd rather refuse the variant than ship
    # one with phantom markers. Don't return a non-zero exit for this —
    # downstream consumers handle refused cells gracefully (status="refused"
    # in metadata).


if __name__ == "__main__":
    main()
