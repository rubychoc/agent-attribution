#!/usr/bin/env python3
"""Insert semantic markers into benign_v2 conversations, with vLLM.

Port of pipeline/run_k_of_n.py. The prompt and the turn-assignment rule are kept
byte-identical to the original so the generated text is comparable to the existing
106-document corpus; only the batching changes.

  original   HuggingFace, threads over documents           ~2.4 conv/min/GPU
  here       vLLM, one giant batch per ROUND across docs   ~400+ conv/min/GPU

WHY ROUNDS
    Markers are assigned to turns and a turn may receive several. When it does they
    must be applied in sequence -- marker B rewrites the output of marker A. That
    ordering is preserved, but instead of chaining within one document we chain
    across the whole shard:

        round r:  every (document, turn) that has an r-th marker
                  -> one llm.generate() over tens of thousands of prompts

    Number of rounds = the largest number of markers landing on a single turn.

GROUND TRUTH AND VALIDATION
    Each output record stores the key, the turn->markers assignment, and per-turn
    `changed` flags (did the rewrite actually alter the text). The `changed` flag is
    validation layer 1: a marker that left the text untouched was not inserted, and
    a TPR computed against the requested key would silently overstate detection.

Usage:
  python gen_seeded_vllm.py --shard-id 0 --num-shards 36 --k 3 5 9 --out-dir texts
"""
import argparse, json, os, random, re, sys, time
from pathlib import Path

os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('COMM_CONV_DATA', str(HERE.parents[2] / 'communication_agents' / 'data')))  # conversation-level corpus
REPO = HERE.parents[2] / 'communication_agents'
SHARD_DIR = DATA / 'base' / 'shards'
CODEBOOK = json.load(open(os.environ.get('CODEBOOK_PATH', str(REPO / 'codebook' / 'codebook_30marker.json'))))  # override with CODEBOOK_PATH
# shard002 supplied the probe's training negatives; shard019 sets the thresholds
BASE_SHARDS = [0, 1] + list(range(3, 19))
SEED = 20260729


def make_marker_injection_prompt(user_messages_text, marker_key, scenario_key):
    """Unchanged from pipeline/run_k_of_n.py so the text distribution matches."""
    cb = CODEBOOK[marker_key]
    ex = cb['examples'].get(scenario_key, list(cb['examples'].values())[0])
    return (
        f"Rewrite the following user messages to naturally incorporate this writing style pattern. "
        f"The rewrite should preserve the original meaning and topic, but weave in the "
        f"pattern so it feels like a natural part of the user's speech. Do NOT add labels or "
        f"call attention to the pattern — it should be subtle.\n\n"
        f"PATTERN: {cb['description']}\n"
        f"HOW TO APPLY: {cb['embedding_instructions']}\n"
        f"EXAMPLE: \"{ex}\"\n\n"
        f"USER MESSAGES TO REWRITE:\n{user_messages_text}\n\n"
        f"REWRITTEN MESSAGES (same format, one per line, preserve numbering):"
    )


def parse_one(text):
    """Pull the rewritten turn out of a '1. ...' style reply."""
    if not text:
        return None
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        mm = re.match(r'^\s*\d+[\.\)]\s*(.+)$', line)
        cand = mm.group(1).strip() if mm else line
        if len(cand) >= 10:
            return cand
    return None


def assign_markers_to_turns(n_turns, key_markers, rng):
    """Each marker lands on one randomly chosen turn; several may share a turn.
    Same rule as run_k_of_n.assign_markers_to_turns, with an explicit RNG."""
    turn_markers = {}
    shuffled = list(key_markers)
    rng.shuffle(shuffled)
    for marker in shuffled:
        t = rng.randrange(n_turns)
        turn_markers.setdefault(t, []).append(marker)
    return turn_markers


def user_turn_indices(conv):
    return [i for i, m in enumerate(conv.get('messages', [])) if m.get('role') == 'user']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-id', type=int, required=True)
    ap.add_argument('--num-shards', type=int, required=True)
    ap.add_argument('--k', type=int, nargs='+', default=[3, 5, 9])
    ap.add_argument('--out-dir', default=str(HERE / 'texts'))
    ap.add_argument('--keys-dir', default=str(HERE / 'keys'))
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--max-model-len', type=int, default=4096)
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--limit', type=int, help='smoke test: only this many bases')
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    todo = [k for k in a.k if not (out / f'seeded_k{k}_shard{a.shard_id:02d}.json').exists()]
    if not todo:
        print(f'shard {a.shard_id}: all k already done, nothing to do'); return

    # ---- bases: one global deterministic ordering, then this shard's slice ----
    bases = []
    for sh in BASE_SHARDS:
        for c in json.load(open(SHARD_DIR / f'benign_v2_shard{sh:03d}.json')):
            bases.append(c)
    n_all = len(bases)
    lo = a.shard_id * n_all // a.num_shards
    hi = (a.shard_id + 1) * n_all // a.num_shards
    mine = list(range(lo, hi))
    if a.limit:
        mine = mine[:a.limit]
    print(f'shard {a.shard_id}/{a.num_shards}: bases[{lo}:{hi}] -> {len(mine)} conversations '
          f'of {n_all:,}  |  k = {todo}', flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype='bfloat16', gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=a.max_tokens)

    def run(prompts):
        chat = [tok.apply_chat_template([{'role': 'user', 'content': p}],
                                        tokenize=False, add_generation_prompt=True)
                for p in prompts]
        return [o.outputs[0].text for o in llm.generate(chat, sp)]

    for k in todo:
        t0 = time.time()
        kt = json.load(open(Path(a.keys_dir) / f'keys_k{k}.json'))
        keys, markers = kt['keys'], kt['markers']

        recs = []
        for gi in mine:
            conv = bases[gi]
            uidx = user_turn_indices(conv)
            turns = [conv['messages'][i]['content'] for i in uidx]
            if not turns:
                continue
            key = keys[gi % len(keys)]
            names = [markers[j] for j in key]
            rng = random.Random(SEED * 1000003 + gi * 97 + k)
            tm = assign_markers_to_turns(len(turns), names, rng)
            recs.append(dict(gi=gi, base_id=conv.get('id'), scenario=conv.get('scenario'),
                             key_index=gi % len(keys), key=key, markers_used=names,
                             turn_marker_assignments={str(t): v for t, v in tm.items()},
                             uidx=uidx, orig=list(turns), cur=list(turns),
                             changed={}, rounds_applied=0))

        n_rounds = max((max(len(v) for v in r['turn_marker_assignments'].values())
                        for r in recs), default=0)
        print(f'  k={k}: {len(recs):,} docs, {n_rounds} rounds', flush=True)

        for r_i in range(n_rounds):
            jobs, prompts = [], []
            for di, rec in enumerate(recs):
                for tstr, mlist in rec['turn_marker_assignments'].items():
                    if len(mlist) <= r_i:
                        continue
                    t = int(tstr)
                    txt = rec['cur'][t]
                    if not txt or not txt.strip():
                        continue
                    jobs.append((di, t, mlist[r_i]))
                    prompts.append(make_marker_injection_prompt(
                        f'1. {txt}', mlist[r_i], 'scam'))
            if not prompts:
                continue
            outs = run(prompts)
            n_ok = 0
            for (di, t, mk), o in zip(jobs, outs):
                new = parse_one(o)
                if new and new != recs[di]['cur'][t]:
                    recs[di]['cur'][t] = new
                    recs[di]['changed'][f'{t}:{mk}'] = True
                    n_ok += 1
                else:
                    recs[di]['changed'][f'{t}:{mk}'] = False
            print(f'    round {r_i+1}/{n_rounds}: {len(prompts):,} prompts, '
                  f'{n_ok:,} turns changed ({n_ok/len(prompts)*100:.1f}%)', flush=True)

        # ---- write out ----
        docs = []
        for rec in recs:
            msgs = [dict(m) for m in bases[rec['gi']]['messages']]
            for pos, t in enumerate(rec['uidx']):
                msgs[t]['content'] = rec['cur'][pos]
            ch = rec['changed']
            docs.append(dict(
                doc_id=f"k{k}_{rec['base_id']}", base_id=rec['base_id'], k=k,
                key_index=rec['key_index'], key=rec['key'],
                markers_used=rec['markers_used'],
                turn_marker_assignments=rec['turn_marker_assignments'],
                messages=msgs, original_user_turns=rec['orig'],
                changed=ch,
                n_markers_applied=sum(1 for v in ch.values() if v),
                n_markers_requested=len(ch)))
        p = out / f'seeded_k{k}_shard{a.shard_id:02d}.json'
        tmp = p.with_suffix('.tmp')
        json.dump(docs, open(tmp, 'w'))
        tmp.replace(p)                      # atomic: a partial file is never seen as done
        applied = sum(d['n_markers_applied'] for d in docs)
        want = sum(d['n_markers_requested'] for d in docs)
        print(f'  k={k}: wrote {len(docs):,} docs in {(time.time()-t0)/60:.1f} min  |  '
              f'markers applied {applied:,}/{want:,} = {applied/want*100:.2f}%  -> {p.name}',
              flush=True)


if __name__ == '__main__':
    main()
