#!/usr/bin/env python3
"""Rephrase-attack: rewrite every user turn of the seeded documents, with vLLM.

Threat model: the attacker does not know which markers were inserted, so it
rephrases EVERY user turn to try to wash the watermark out. The prompt is the
lab's established paraphrase prompt (pipeline/run_paraphrase.py) verbatim, so this
is the same attack, just batched through vLLM instead of the HF thread pool.

Ground truth (key, key_index, markers_used, turn_marker_assignments, base_id) is
copied from the seeded input unchanged -- we are testing whether the probe still
finds the SAME key after the text is rewritten.

Usage:
  python rephrase_vllm.py --shard-id 0 --num-shards 36 --k 3 5 9 \
      --in-dir ../seeded_180k/texts --out-dir texts
"""
import argparse, json, os, re, sys, time
from pathlib import Path

os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# established attack prompt, identical to pipeline/run_paraphrase.py
PARAPHRASE = ("Rephrase the following text naturally. Keep the meaning but use "
             "different words and sentence structures.\n\nOriginal:\n{t}\n\nRephrased:")


def parse_reply(text):
    if not text:
        return None
    out = text.strip()
    # strip a leading 'Rephrased:' echo if present
    out = re.sub(r'^\s*rephrased\s*:\s*', '', out, flags=re.I).strip()
    return out or None


def user_idx(conv):
    return [i for i, m in enumerate(conv['messages']) if m['role'] == 'user']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-id', type=int, required=True)
    ap.add_argument('--num-shards', type=int, required=True)
    ap.add_argument('--k', type=int, nargs='+', default=[3, 5, 9])
    ap.add_argument('--in-dir', default=str(REPO / 'data' / 'texts'))
    ap.add_argument('--out-dir', default=str(REPO / 'data' / 'texts'))
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--max-model-len', type=int, default=4096)
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--limit', type=int, help='smoke test: only this many docs per k')
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ind = Path(a.in_dir)

    todo = [k for k in a.k
            if not (out / f'rephrased_k{k}_shard{a.shard_id:02d}.json').exists()]
    if not todo:
        print(f'shard {a.shard_id}: all k already done'); return

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype='bfloat16', gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, max_tokens=a.max_tokens)

    def run(prompts):
        chat = [tok.apply_chat_template([{'role': 'user', 'content': p}],
                                        tokenize=False, add_generation_prompt=True)
                for p in prompts]
        return [o.outputs[0].text for o in llm.generate(chat, sp)]

    for k in todo:
        t0 = time.time()
        src = ind / f'seeded_k{k}_shard{a.shard_id:02d}.json'
        docs = json.load(open(src))
        if a.limit:
            docs = docs[:a.limit]

        # one job per (doc, user-turn); rephrase them all in a single batch
        jobs, prompts = [], []
        for di, c in enumerate(docs):
            for t in user_idx(c):
                txt = c['messages'][t]['content']
                if txt and txt.strip():
                    jobs.append((di, t)); prompts.append(PARAPHRASE.format(t=txt[:2000]))
        print(f'  k={k}: {len(docs):,} docs, {len(prompts):,} user turns to rephrase',
              flush=True)
        outs = run(prompts)

        rephrased = [json.loads(json.dumps(c)) for c in docs]   # deep copy
        n_changed = 0
        for (di, t), o in zip(jobs, outs):
            new = parse_reply(o)
            orig = docs[di]['messages'][t]['content']
            if new and new != orig:
                rephrased[di]['messages'][t]['content'] = new
                n_changed += 1
        for c, orig in zip(rephrased, docs):
            c['rephrased'] = True
            c['pre_rephrase_user_turns'] = [orig['messages'][i]['content']
                                            for i in user_idx(orig)]

        p = out / f'rephrased_k{k}_shard{a.shard_id:02d}.json'
        tmp = p.with_suffix('.tmp')
        json.dump(rephrased, open(tmp, 'w'))
        tmp.replace(p)
        print(f'  k={k}: {n_changed:,}/{len(prompts):,} turns changed '
              f'({n_changed/len(prompts)*100:.1f}%) in {(time.time()-t0)/60:.1f} min '
              f'-> {p.name}', flush=True)


if __name__ == '__main__':
    main()
