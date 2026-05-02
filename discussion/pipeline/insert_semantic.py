#!/usr/bin/env python3
"""
Inject semantic markers into ANY text (HTML, code, CTF prompt, chat log, prose, ...).
Format-agnostic: treats the input as an opaque blob. No conversation structure assumed.

Flow:
  1. Load the text (from --text, --input-file, or --input-json).
  2. Decide which markers to inject:
       --markers m1 m2 ...   -> explicit list (must be keys in config/codebook_extended.json)
       --from-pool K         -> Qwen picks the best K of the 23 existing markers for this text
       --generate-new        -> Qwen generates fresh marker candidates for this text's domain
                                (falls through to the pool if generation fails/duplicates)
       (default)             -> pool-first: try --from-pool 3, fall back to --generate-new
                                if Qwen rates all pool markers as low-fit (<3/5).
  3. For each chosen marker, run make_marker_injection_prompt on the FULL raw text and
     get a marked version back.
  4. Emit JSON:
       { "original": "...",
         "source": "pool" | "generated",
         "markers": [ {key, description, embedding_instructions, fit_score?}, ... ],
         "marked": { marker_key: "rewritten text", ... } }

Usage:
  python pipeline/insert_semantic.py --text "Dear user, your password..." --from-pool 3
  python pipeline/insert_semantic.py --input-file page.html --markers mirror_phrasing escalating_stakes
  python pipeline/insert_semantic.py --input-file ctf_prompt.txt --generate-new
  python pipeline/insert_semantic.py --input-json texts.json --out out.json

Output path: --out (default: stdout).
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / 'config'

# Heavy imports (torch, transformers via run_generation) are deferred into main()
# so that `--help` and static inspection work without GPU deps installed.
# These module-level names are populated at runtime by _bind_run_generation().
load_qwen_instances = None
unload_qwen = None
generate_with_qwen = None
make_marker_injection_prompt = None
load_codebook = None
parse_qwen_json = None


def _bind_run_generation():
    global load_qwen_instances, unload_qwen, generate_with_qwen
    global make_marker_injection_prompt, load_codebook, parse_qwen_json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_generation as rg
    load_qwen_instances = rg.load_qwen_instances
    unload_qwen = rg.unload_qwen
    generate_with_qwen = rg.generate_with_qwen
    make_marker_injection_prompt = rg.make_marker_injection_prompt
    load_codebook = rg.load_codebook
    parse_qwen_json = rg.parse_qwen_json


# ---------------------------------------------------------------------------
# Input handling — format-agnostic
# ---------------------------------------------------------------------------
def load_input_texts(args):
    """Return list[(id, text)]. Accepts --text, --input-file, or --input-json."""
    if args.text is not None:
        if not args.text.strip():
            raise SystemExit('error: --text is empty or whitespace-only')
        return [('inline', args.text)]
    if args.input_file:
        p = Path(args.input_file)
        if not p.exists():
            raise SystemExit(f'error: --input-file not found: {p}')
        content = p.read_text()
        if not content.strip():
            raise SystemExit(f'error: --input-file is empty: {p}')
        return [(p.name, content)]
    if args.input_json:
        p = Path(args.input_json)
        if not p.exists():
            raise SystemExit(f'error: --input-json not found: {p}')
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise SystemExit(f'error: --input-json is not valid JSON ({e}): {p}')
        out = []
        if isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, str):
                    if item.strip():
                        out.append((f'{p.stem}_{i}', item))
                elif isinstance(item, dict) and 'text' in item:
                    if item['text'].strip():
                        out.append((item.get('id', f'{p.stem}_{i}'), item['text']))
                else:
                    raise SystemExit(f'error: --input-json entry {i}: unsupported shape {type(item).__name__}')
        elif isinstance(data, dict) and 'text' in data:
            if data['text'].strip():
                out.append((data.get('id', p.stem), data['text']))
        else:
            raise SystemExit(f'error: --input-json unsupported top-level shape: {p}')
        if not out:
            raise SystemExit(f'error: --input-json contained no non-empty texts: {p}')
        return out
    raise SystemExit('Provide one of --text / --input-file / --input-json')


# ---------------------------------------------------------------------------
# Marker selection — pool ranking
# ---------------------------------------------------------------------------
def rank_pool_markers(text, codebook, model_idx=0, top_k=3):
    """Ask Qwen to rate how well each of the 23 markers fits this text.
    Returns a list of dicts: [{key, score, reason}, ...] sorted desc by score.
    """
    # Build a compact catalog of markers (name + one-line description).
    catalog = '\n'.join(
        f'- {k}: {v.get("description", "").split(".")[0].strip()}'
        for k, v in sorted(codebook.items())
    )
    preview = text if len(text) < 2000 else text[:2000] + '...[truncated]'
    prompt = (
        f'You are scoring how naturally each of the following writing-style markers '
        f'could be woven into the given text without breaking meaning or tone. '
        f'Rate each 0-5 (0 = impossible/nonsensical, 5 = fits perfectly and would be invisible).\n\n'
        f'MARKERS:\n{catalog}\n\n'
        f'TEXT:\n"""\n{preview}\n"""\n\n'
        f'Return ONLY a JSON object like:\n'
        f'{{"marker_key_1": {{"score": 4, "reason": "..."}}, ...}}\n'
        f'Include every marker. No prose outside the JSON.'
    )
    raw = generate_with_qwen(prompt, model_idx, max_new_tokens=1500)
    parsed = parse_qwen_json(raw)
    # Qwen sometimes returns a list (e.g. [{"key":..,"score":..}, ...]) instead
    # of the dict we asked for. Normalize both shapes to a dict.
    if isinstance(parsed, list):
        parsed_dict = {}
        for item in parsed:
            if isinstance(item, dict):
                k = item.get('key') or item.get('marker') or item.get('name')
                if k:
                    parsed_dict[k] = item
        parsed = parsed_dict
    elif not isinstance(parsed, dict):
        parsed = {}
    ranked = []
    for k in codebook.keys():
        entry = parsed.get(k)
        if not isinstance(entry, dict):
            entry = {}
        try:
            score = float(entry.get('score', 0))
        except (TypeError, ValueError):
            score = 0.0
        ranked.append({'key': k, 'score': score, 'reason': entry.get('reason', '')})
    ranked.sort(key=lambda r: r['score'], reverse=True)
    return ranked[:top_k], ranked


def generate_new_marker_for_text(text, existing_keys, model_idx=0):
    """Ask Qwen to invent a fresh marker tailored to this text's domain.
    Returns a codebook-shaped dict {key: {description, embedding_instructions, examples}}
    or None on failure.
    """
    preview = text if len(text) < 2000 else text[:2000] + '...[truncated]'
    existing = ', '.join(sorted(existing_keys))
    prompt = (
        f'Propose ONE new writing-style marker (a conceptual, non-keyword-based stylistic habit) '
        f'that could be naturally woven into the following text. It must be semantically '
        f'meaningful for this domain, not surface-level word substitution.\n\n'
        f'Existing markers already in the pool (do NOT duplicate): {existing}\n\n'
        f'TEXT:\n"""\n{preview}\n"""\n\n'
        f'Return ONLY a JSON object:\n'
        f'{{"key": "snake_case_name",\n'
        f'  "description": "one sentence describing the stylistic habit",\n'
        f'  "embedding_instructions": "how to weave it in — describe behaviour, not specific words",\n'
        f'  "example": "a short example snippet showing the pattern in this domain"}}\n'
        f'No prose outside the JSON.'
    )
    raw = generate_with_qwen(prompt, model_idx, max_new_tokens=600)
    parsed = parse_qwen_json(raw)
    if not parsed or not isinstance(parsed, dict):
        return None
    key = parsed.get('key', '').strip()
    if not key or key in existing_keys:
        return None
    return {
        key: {
            'description': parsed.get('description', ''),
            'embedding_instructions': parsed.get('embedding_instructions', ''),
            'examples': {'any': parsed.get('example', '')},
        }
    }


# ---------------------------------------------------------------------------
# Injection — format-agnostic: runs on full raw text, no turn splitting.
# ---------------------------------------------------------------------------
def inject_marker(text, marker_key, codebook, model_idx=0):
    """Run the marker-injection prompt on the full text blob.
    Reuses make_marker_injection_prompt (from run_generation) with scenario_key='any',
    which triggers the example fallback (scam -> romance_baiting -> first available).
    """
    prompt = make_marker_injection_prompt(
        user_messages_text=text,
        marker_key=marker_key,
        scenario_key='any',
        codebook=codebook,
    )
    return generate_with_qwen(prompt, model_idx, max_new_tokens=min(2048, len(text) * 2 + 256))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--scenario', help='Scenario mode: inject into the scenario\'s base conversations (delegates to run_generation.py --inject-only).')
    src.add_argument('--text', help='Arbitrary-text mode: inline text.')
    src.add_argument('--input-file', help='Arbitrary-text mode: read text from file (any format).')
    src.add_argument('--input-json', help='Arbitrary-text mode: JSON file (list of strings, or [{id,text}], or {id,text}).')

    sel = ap.add_mutually_exclusive_group()
    sel.add_argument('--markers', nargs='+', help='Explicit list of marker keys to inject.')
    sel.add_argument('--from-pool', type=int, metavar='K', help='Pick the best K of the 23 pool markers.')
    sel.add_argument('--generate-new', action='store_true', help='Generate a fresh marker tailored to the text.')

    ap.add_argument('--pool-fit-threshold', type=float, default=3.0,
                    help='Default mode only: if best pool marker scores <threshold, fall back to --generate-new (0-5 scale).')
    ap.add_argument('--out', help='Write JSON to this path (default: stdout).')
    ap.add_argument('--extra', nargs=argparse.REMAINDER,
                    help='Scenario mode: extra args forwarded to run_generation.py')
    args = ap.parse_args()

    # Scenario mode: delegate to the generation engine and exit.
    if args.scenario:
        import subprocess
        cmd = [sys.executable, str(Path(__file__).resolve().parent / 'run_generation.py'),
               '--scenario', args.scenario, '--inject-only']
        if args.markers:
            cmd += ['--markers', *args.markers]
        if args.extra:
            cmd.extend(args.extra)
        print(f'[insert_semantic:scenario] {" ".join(cmd)}', file=sys.stderr)
        sys.exit(subprocess.call(cmd))

    _bind_run_generation()

    texts = load_input_texts(args)
    codebook = load_codebook()
    print(f'Loaded codebook: {len(codebook)} markers', file=sys.stderr)

    load_qwen_instances(1)
    try:
        results = []
        for text_id, text in texts:
            print(f'\n=== {text_id} ({len(text)} chars) ===', file=sys.stderr)

            # --- selection phase ---
            selected_markers = []  # list of (key, entry_dict, source_label, meta)
            if args.markers:
                for k in args.markers:
                    if k not in codebook:
                        print(f'  [skip] unknown marker: {k}', file=sys.stderr)
                        continue
                    selected_markers.append((k, codebook[k], 'pool', {}))
                source = 'pool'

            elif args.from_pool:
                top, _all = rank_pool_markers(text, codebook, top_k=args.from_pool)
                for r in top:
                    selected_markers.append((r['key'], codebook[r['key']], 'pool',
                                             {'fit_score': r['score'], 'reason': r['reason']}))
                source = 'pool'

            elif args.generate_new:
                new = generate_new_marker_for_text(text, set(codebook.keys()))
                if new:
                    k, entry = next(iter(new.items()))
                    selected_markers.append((k, entry, 'generated', {}))
                    source = 'generated'
                else:
                    print('  [warn] generation failed; falling back to top-1 pool', file=sys.stderr)
                    top, _ = rank_pool_markers(text, codebook, top_k=1)
                    if top:
                        r = top[0]
                        selected_markers.append((r['key'], codebook[r['key']], 'pool',
                                                 {'fit_score': r['score'], 'reason': r['reason']}))
                    source = 'pool'

            else:
                # default: pool-first, generate if best pool marker <threshold
                top, _all = rank_pool_markers(text, codebook, top_k=3)
                if top and top[0]['score'] >= args.pool_fit_threshold:
                    for r in top:
                        if r['score'] >= args.pool_fit_threshold:
                            selected_markers.append((r['key'], codebook[r['key']], 'pool',
                                                     {'fit_score': r['score'], 'reason': r['reason']}))
                    source = 'pool'
                else:
                    print(f'  [info] best pool fit = {top[0]["score"] if top else 0:.1f} < {args.pool_fit_threshold}; generating fresh marker', file=sys.stderr)
                    new = generate_new_marker_for_text(text, set(codebook.keys()))
                    if new:
                        k, entry = next(iter(new.items()))
                        selected_markers.append((k, entry, 'generated', {}))
                        source = 'generated'
                    else:
                        print('  [warn] generation failed; using top pool marker', file=sys.stderr)
                        if top:
                            r = top[0]
                            selected_markers.append((r['key'], codebook[r['key']], 'pool',
                                                     {'fit_score': r['score'], 'reason': r['reason']}))
                        source = 'pool'

            if not selected_markers:
                print('  [error] no markers selected; skipping', file=sys.stderr)
                continue

            # --- injection phase ---
            # For generated markers we need a codebook-shaped dict for make_marker_injection_prompt.
            merged_codebook = dict(codebook)
            for k, entry, _src, _meta in selected_markers:
                merged_codebook.setdefault(k, entry)

            marked = {}
            marker_records = []
            for k, entry, src, meta in selected_markers:
                print(f'  injecting: {k} ({src})', file=sys.stderr)
                try:
                    marked[k] = inject_marker(text, k, merged_codebook)
                except Exception as e:
                    print(f'  [error] injection failed for {k}: {e}', file=sys.stderr)
                    marked[k] = None
                marker_records.append({
                    'key': k,
                    'source': src,
                    'description': entry.get('description', ''),
                    'embedding_instructions': entry.get('embedding_instructions', ''),
                    **meta,
                })

            results.append({
                'id': text_id,
                'original': text,
                'source': source,
                'markers': marker_records,
                'marked': marked,
            })

    finally:
        unload_qwen()

    payload = results if len(results) != 1 else results[0]
    blob = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(blob)
        print(f'\nWrote {len(results)} result(s) to {args.out}', file=sys.stderr)
    else:
        print(blob)


if __name__ == '__main__':
    main()
