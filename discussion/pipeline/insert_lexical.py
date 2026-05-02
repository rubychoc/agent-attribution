#!/usr/bin/env python3
"""
Insert lexical canary values (exact-match strings) into ANY text.

One job: take text + concrete canary instances (from instantiate_canaries.py) and
produce text with those values woven in naturally. The exact canary VALUE must
survive verbatim for string-match detection later.

Scenario mode:
  Delegates to run_generation.py --canary-only for a registered scenario. Outputs
  land in the standard scenario layout (<data>/.../canary_texts/ + canary_ground_truth.json).

Arbitrary-text mode:
  Accepts any text blob (HTML, code, prose, chat). Qwen rewrites it to naturally
  incorporate each canary. Validates post-hoc that every canary value is present
  verbatim.

Usage — scenario mode:
  python pipeline/insert_lexical.py --scenario tech_support_scam

Usage — arbitrary text:
  # With pre-generated canary instances (from instantiate_canaries.py):
  python pipeline/insert_lexical.py --input-file doc.txt --canaries canaries.json --out marked.json

  # Or let the script instantiate them on the fly from the pool for a given tier/scenario:
  python pipeline/insert_lexical.py --input-file doc.txt --tier malicious --scenario tech_support_scam --n 3 --out marked.json

Output (arbitrary-text mode) JSON:
  { "id": ..., "original": "...", "canaries": [{...}], "marked": "...",
    "validation": {canary_uid: true/false, ...} }
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

from canary_utils import (  # noqa: E402
    generate_canary_instance,
    make_canary_injection_prompt,
    validate_canary_in_text,
)


# ---------------------------------------------------------------------------
# Arbitrary-text input loading
# ---------------------------------------------------------------------------
def load_input_texts(args):
    if args.text is not None:
        t = args.text.strip()
        if not t:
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
            raw = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise SystemExit(f'error: --input-json is not valid JSON ({e}): {p}')
        out = []
        if isinstance(raw, list):
            for i, it in enumerate(raw):
                if isinstance(it, str):
                    if it.strip():
                        out.append((f'{p.stem}_{i}', it))
                elif isinstance(it, dict) and 'text' in it:
                    if it['text'].strip():
                        out.append((it.get('id', f'{p.stem}_{i}'), it['text']))
                else:
                    raise SystemExit(f'error: --input-json entry {i}: unsupported shape')
        elif isinstance(raw, dict) and 'text' in raw:
            if raw['text'].strip():
                out.append((raw.get('id', p.stem), raw['text']))
        else:
            raise SystemExit('error: --input-json top-level shape not recognized '
                             '(expected list[str] | list[{id,text}] | {id,text})')
        if not out:
            raise SystemExit(f'error: --input-json contained no non-empty texts: {p}')
        return out
    if getattr(args, 'inject_output', None):
        p = Path(args.inject_output)
        if not p.exists():
            raise SystemExit(f'error: --inject-output not found: {p}')
        raw = json.loads(p.read_text())
        # Output from insert_semantic.py: dict (single) or list of records.
        records = raw if isinstance(raw, list) else [raw]
        out = []
        for rec in records:
            rid = rec.get('id', 'rec')
            for mk, txt in (rec.get('marked') or {}).items():
                if txt and txt.strip():
                    out.append((f'{rid}::semantic_{mk}', txt))
        if not out:
            raise SystemExit(f'error: --inject-output had no non-empty marked texts: {p}')
        return out
    return None


def load_or_make_canaries(args):
    """Return list of canary instance dicts (dict with value/context/type/uid)."""
    if args.canaries:
        data = json.loads(Path(args.canaries).read_text())
        if not isinstance(data, list):
            raise SystemExit(f'{args.canaries}: expected a JSON list of canary instances')
        return data
    # instantiate from the pool via instantiate_canaries.py
    cmd = [sys.executable, str(PIPELINE_DIR / 'instantiate_canaries.py'),
           '--n', str(args.n)]
    if args.tier: cmd += ['--tier', args.tier]
    if args.scenario: cmd += ['--scenario', args.scenario]
    if args.templates_file: cmd += ['--templates-file', args.templates_file]
    cmd += ['--unique-types']
    print(f'[insert_lexical] instantiating: {" ".join(cmd)}', file=sys.stderr)
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


# ---------------------------------------------------------------------------
# Arbitrary-text injection via Qwen
# ---------------------------------------------------------------------------
def inject_arbitrary(texts, canaries):
    # Defer Qwen import
    sys.path.insert(0, str(PIPELINE_DIR))
    import run_generation as rg
    rg.load_qwen_instances(1)
    try:
        results = []
        for tid, text in texts:
            marked = text
            per_canary_validation = {}
            for inst in canaries:
                prompt = make_canary_injection_prompt(marked, inst)
                rewritten = rg.generate_with_qwen(prompt, 0, max_new_tokens=min(2048, len(marked) * 2 + 256))
                ok = validate_canary_in_text(rewritten, inst)
                if not ok:
                    # Value got paraphrased away; stitch the context sentence
                    # onto the rewritten blob to guarantee the value survives.
                    print(f'  [{tid}::{inst["type"]}] value missing after rewrite; '
                          f'appending context to preserve verbatim value', file=sys.stderr)
                    rewritten = rewritten.rstrip() + '\n\n' + inst['context']
                    ok = validate_canary_in_text(rewritten, inst)
                per_canary_validation[inst['uid']] = ok
                marked = rewritten
            results.append({
                'id': tid,
                'original': text,
                'canaries': canaries,
                'marked': marked,
                'validation': per_canary_validation,
            })
        return results
    finally:
        rg.unload_qwen()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # --scenario is dual-purpose:
    #   (a) if no text input is given, it means "scenario mode" and delegates to run_generation.py
    #   (b) if text input IS given, it filters the template pool to that scenario
    ap.add_argument('--scenario',
                    help='Without any --text/--input-*: scenario mode, inject into the scenario\'s base conversations. '
                         'With --text/--input-*: filter the template pool to templates assigned to this scenario.')

    text_src = ap.add_mutually_exclusive_group()
    text_src.add_argument('--text', help='Arbitrary-text mode: inline text')
    text_src.add_argument('--input-file', help='Arbitrary-text mode: read from file')
    text_src.add_argument('--input-json', help='Arbitrary-text mode: list[str] | list[{id,text}] | {id,text}')
    text_src.add_argument('--inject-output',
                          help='Arbitrary-text mode: read the JSON produced by insert_semantic.py and insert canaries into each marked variant')

    # Canary source (arbitrary-text mode only)
    ap.add_argument('--canaries', help='JSON file with pre-instantiated canary instances')
    ap.add_argument('--tier', choices=['benign', 'malicious'],
                    help='If no --canaries: instantiate from this tier\'s pool')
    ap.add_argument('--templates-file', help='If no --canaries: instantiate from this template file')
    ap.add_argument('--n', type=int, default=3, help='Number of canaries to instantiate if not provided')

    ap.add_argument('--out', help='Arbitrary-text mode: write output JSON here (default stdout)')
    ap.add_argument('--extra', nargs=argparse.REMAINDER,
                    help='Scenario mode: extra args forwarded to run_generation.py')
    args = ap.parse_args()

    has_text_input = bool(args.text or args.input_file or args.input_json or args.inject_output)

    if args.scenario and not has_text_input:
        # Scenario mode: delegate
        cmd = [sys.executable, str(PIPELINE_DIR / 'run_generation.py'),
               '--scenario', args.scenario, '--canary-only']
        if args.extra:
            cmd.extend(args.extra)
        print(f'[insert_lexical:scenario] {" ".join(cmd)}', file=sys.stderr)
        sys.exit(subprocess.call(cmd))

    if not has_text_input:
        sys.exit('Provide either --scenario (alone, for scenario mode) or --text/--input-file/--input-json (arbitrary-text mode).')

    texts = load_input_texts(args)

    canaries = load_or_make_canaries(args)
    if not canaries:
        sys.exit('No canaries provided. Use --canaries or (--tier [--scenario]).')
    print(f'[insert_lexical] {len(texts)} text(s) x {len(canaries)} canary(ies)', file=sys.stderr)

    results = inject_arbitrary(texts, canaries)
    payload = results[0] if len(results) == 1 else results
    blob = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(blob)
        print(f'[ok] wrote output to {args.out}', file=sys.stderr)
    else:
        print(blob)


if __name__ == '__main__':
    main()
