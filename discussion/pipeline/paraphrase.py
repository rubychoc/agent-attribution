#!/usr/bin/env python3
"""
Paraphrase ANY text (no scenario required, no conversation structure assumed).
Thin wrapper around run_paraphrase.paraphrase_text.

Usage:
  python pipeline/paraphrase.py --text "..."
  python pipeline/paraphrase.py --input-file doc.txt --out rephrased.txt
  python pipeline/paraphrase.py --input-json texts.json --out rephrased.json
  # batch the marked-output from insert_semantic.py:
  python pipeline/paraphrase.py --inject-output marked.json --out marked_paraphrased.json

Input forms for --input-json: list[str] | list[{id,text}] | {id,text}.
With --inject-output the script reads the JSON produced by insert_semantic.py
and paraphrases each `marked[marker]` text, emitting the same shape plus a
`marked_paraphrased` dict per record.
"""
import argparse
import json
import sys
from pathlib import Path

SCRIPT_BASE = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_BASE.parent
# pipeline/ is already on sys.path if invoked as `python pipeline/paraphrase.py`,
# but add it explicitly so `import run_paraphrase` works regardless of how it's called.
sys.path.insert(0, str(SCRIPT_BASE))


def load_inputs(args):
    """Return list[(id, text)] or list[record_dict] when --inject-output."""
    if args.inject_output:
        p = Path(args.inject_output)
        if not p.exists():
            raise SystemExit(f'error: --inject-output not found: {p}')
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise SystemExit(f'error: --inject-output is not valid JSON ({e}): {p}')
        records = data if isinstance(data, list) else [data]
        return ('inject', records)
    if args.text is not None:
        if not args.text.strip():
            raise SystemExit('error: --text is empty or whitespace-only')
        return ('plain', [('inline', args.text)])
    if args.input_file:
        p = Path(args.input_file)
        if not p.exists():
            raise SystemExit(f'error: --input-file not found: {p}')
        content = p.read_text()
        if not content.strip():
            raise SystemExit(f'error: --input-file is empty: {p}')
        return ('plain', [(p.name, content)])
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
                    raise SystemExit(f'error: --input-json entry {i}: bad shape')
        elif isinstance(raw, dict) and 'text' in raw:
            if raw['text'].strip():
                out.append((raw.get('id', p.stem), raw['text']))
        else:
            raise SystemExit(f'error: --input-json unsupported top-level shape: {p}')
        if not out:
            raise SystemExit(f'error: --input-json contained no non-empty texts: {p}')
        return ('plain', out)
    raise SystemExit('Provide one of --text / --input-file / --input-json / --inject-output')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--scenario', nargs='+',
                     help='Scenario mode: paraphrase a registered scenario\'s marked/canary/k-of-n texts (delegates to pipeline/run_paraphrase.py).')
    src.add_argument('--text', help='Inline text.')
    src.add_argument('--input-file', help='File (any format) containing text.')
    src.add_argument('--input-json', help='JSON: list[str] | list[{id,text}] | {id,text}.')
    src.add_argument('--inject-output', help='Output JSON from insert_semantic.py; paraphrases each marked text.')
    ap.add_argument('--out', help='Write output here (default stdout).')
    ap.add_argument('--max-new-tokens', type=int, default=512)
    ap.add_argument('--max-input-len', type=int, default=2000)
    ap.add_argument('--extra', nargs=argparse.REMAINDER,
                    help='Scenario mode: extra args forwarded to run_paraphrase.py')
    args = ap.parse_args()

    # Scenario mode: delegate to the scenario-aware paraphrase wrapper.
    if args.scenario:
        import subprocess
        cmd = [sys.executable, str(Path(__file__).resolve().parent / 'run_paraphrase.py'),
               '--scenario', *args.scenario]
        if args.extra:
            cmd.extend(args.extra)
        print(f'[paraphrase:scenario] {" ".join(cmd)}', file=sys.stderr)
        sys.exit(subprocess.call(cmd))

    kind, items = load_inputs(args)

    # Defer heavy imports so --help works without torch.
    import run_paraphrase as impl  # pipeline/run_paraphrase.py
    models, locks, tokenizer = impl.load_qwen_instances()

    def para(t):
        return impl.paraphrase_text(
            t, 0, models, locks, tokenizer,
            max_input_len=args.max_input_len,
            max_new_tokens=args.max_new_tokens,
        )

    try:
        if kind == 'plain':
            results = []
            for tid, text in items:
                print(f'  paraphrasing {tid} ({len(text)} chars)', file=sys.stderr)
                results.append({'id': tid, 'original': text, 'paraphrased': para(text)})
            payload = results[0] if len(results) == 1 else results

        elif kind == 'inject':
            # items is list of records from insert_semantic.py
            out_records = []
            for rec in items:
                marked_para = {}
                for mk, txt in (rec.get('marked') or {}).items():
                    if not txt:
                        marked_para[mk] = None
                        continue
                    print(f'  paraphrasing {rec.get("id","?")}::{mk} ({len(txt)} chars)', file=sys.stderr)
                    marked_para[mk] = para(txt)
                out_records.append({**rec, 'marked_paraphrased': marked_para})
            payload = out_records[0] if len(out_records) == 1 else out_records
    finally:
        # Mirror unload_qwen behavior but defensive
        try:
            import torch, gc
            del models
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    blob = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(blob)
        print(f'Wrote output to {args.out}', file=sys.stderr)
    else:
        print(blob)


if __name__ == '__main__':
    main()
