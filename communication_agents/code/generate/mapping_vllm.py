#!/usr/bin/env python3
"""Mapping-attack: full-knowledge adversary that swaps semantic canaries 1:1.

Threat model (full knowledge). The attacker has the universe N (30 properties),
the defender's activation probe, and its per-marker detection thresholds, plus a
FIXED 1:1 map sigma over N (a derangement -- every property maps to a different
property, bijectively). For each seeded conversation it:

  1. DETECTS the present properties with the probe: marker j is "present" iff its
     per-conversation score docmax[d,j] >= thr[j] (thr calibrated on the held-out
     clean shard at --det-fpr, default 0.005). This is the same probe+thresholds
     the defender uses -- the attacker is granted them.
  2. LOCALIZES each detected marker to the user turn that maximizes its per-turn
     probe score (probe rows map 1:1, in order, to user turns).
  3. REMOVES + REPLACES: each affected user turn is rewritten by an LLM to no
     longer express the detected properties localized there, and to instead
     express their sigma-images. Turns with no detection are left untouched.

The rewritten conversation is what enters the vendor's logs. Ground truth
(key, key_index, markers_used, turn_marker_assignments, base_id) is copied from
the seeded input UNCHANGED: the eval then tests whether the defender still finds
the ORIGINAL key K (evasion should drop it) and whether the mapped key sigma(K)
now appears (displacement). Runs on the seeded/marked set only.

Usage:
  python mapping_vllm.py --shard-id 0 --num-shards 36 --k 3 5 9 \
      --texts-dir ../seeded_180k/texts \
      --npz-dir   ../plot_handoff/raw/seeded \
      --cal-npz   ../plot_handoff/raw/clean/clean_shard019.npz \
      --map       marker_map.json \
      --out-dir   texts
"""
import argparse, hashlib, json, os, re, time
from pathlib import Path

import numpy as np

os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# The map's sigma content-hash, asserted at load so a reuse can never silently
# pick up a different map. Matches seeded_180k_mapping/marker_map.json.
EXPECTED_SIGMA_SHA256 = 'ed06b090facd21f4'   # first 16 hex chars

CODEBOOK_PATH = ('/groups/yisroel_dtgroup/Users/benchayi/'
                 'agent_attribution/config/codebook_30marker.json')


def load_map(path):
    m = json.load(open(path))
    sigma = m['sigma']
    h = hashlib.sha256(json.dumps(sigma, sort_keys=True).encode()).hexdigest()
    assert h.startswith(EXPECTED_SIGMA_SHA256), (
        f'map sha mismatch: {h[:16]} != {EXPECTED_SIGMA_SHA256}')
    markers = m['markers']
    assert set(sigma) == set(markers) == set(sigma.values()), 'map not a bijection'
    assert all(sigma[k] != k for k in markers), 'map has a fixed point'
    return markers, sigma


def make_prompt(text, remove_keys, insert_keys, cb):
    """Rewrite ONE user turn: drop the detected properties, add their images."""
    rem = '\n'.join(f'- {k}: {cb[k]["description"]}' for k in remove_keys)
    ins = '\n'.join(f'- {cb[k]["description"]} '
                    f'({cb[k]["embedding_instructions"]})' for k in insert_keys)
    return (
        "Rewrite the message below. It currently exhibits certain writing-style "
        "patterns that you must REMOVE, and you must instead weave in different "
        "patterns naturally. Preserve the original meaning, topic, and intent of "
        "the message; change only the stylistic patterns. Do NOT add labels or "
        "call attention to the patterns.\n\n"
        f"REMOVE these patterns (rewrite so they are no longer present):\n{rem}\n\n"
        f"INSTEAD express these patterns naturally:\n{ins}\n\n"
        f"MESSAGE TO REWRITE:\n{text}\n\n"
        "REWRITTEN MESSAGE (same meaning, patterns swapped, no preamble):"
    )


def parse_reply(text):
    if not text:
        return None
    out = re.sub(r'^\s*rewritten message\s*:?\s*', '', text.strip(), flags=re.I)
    return out.strip() or None


def user_msg_indices(conv):
    return [i for i, m in enumerate(conv['messages']) if m['role'] == 'user']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard-id', type=int, required=True)
    ap.add_argument('--num-shards', type=int, required=True)   # informational; sharding is by file
    ap.add_argument('--k', type=int, nargs='+', default=[3, 5, 9])
    ap.add_argument('--texts-dir', default=str(REPO / 'data' / 'texts'))
    ap.add_argument('--npz-dir', default=str(REPO / 'data' / 'scores'))
    ap.add_argument('--cal-npz', default=str(REPO / 'data' / 'clean' / 'clean_shard019.npz'))
    ap.add_argument('--map', default=str(REPO / 'codebook' / 'marker_map.json'))
    ap.add_argument('--codebook', default=CODEBOOK_PATH)
    ap.add_argument('--det-fpr', type=float, default=0.005,
                    help='per-marker calibration target the attacker detects at')
    ap.add_argument('--out-dir', default=str(REPO / 'data' / 'texts'))
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--max-model-len', type=int, default=4096)
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--limit', type=int, help='smoke test: only this many docs per k')
    a = ap.parse_args()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    markers, sigma = load_map(a.map)
    cb = json.load(open(a.codebook))
    midx = {m: i for i, m in enumerate(markers)}

    # per-marker detection thresholds from the held-out calibration shard
    cal = np.load(a.cal_npz)['docmax']
    thr = np.nextafter(np.quantile(cal, 1 - a.det_fpr, axis=0), np.inf)

    todo = [k for k in a.k
            if not (out / f'mapped_k{k}_shard{a.shard_id:02d}.json').exists()]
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
        docs = json.load(open(Path(a.texts_dir) / f'seeded_k{k}_shard{a.shard_id:02d}.json'))
        z = np.load(Path(a.npz_dir) / f'seeded_k{k}_shard{a.shard_id:02d}.npz', allow_pickle=True)
        if a.limit:
            docs = docs[:a.limit]
        n = len(docs)
        assert len(z['docmax']) >= n
        # alignment guard: texts and npz must be the same docs in the same order
        assert all(str(z['base_ids'][i]) == str(docs[i]['base_id']) for i in range(min(n, 50))), \
            'texts/npz base_id misalignment'

        docmax = z['docmax']; turnprobs = z['turnprobs']; off = z['turn_offsets']
        fired = docmax >= thr                       # [N,30] attacker detections

        # build one rewrite job per (doc, affected user turn)
        jobs, prompts = [], []
        per_doc_plan = []
        for di in range(n):
            umsg = user_msg_indices(docs[di])       # message indices of user turns
            rows = turnprobs[off[di]:off[di + 1]]    # per-user-turn probe scores, in order
            det = [j for j in range(30) if fired[di, j]]
            # localize each detected marker to its argmax user turn
            turn_removes = {}                        # user-turn-ordinal -> [marker names]
            for j in det:
                t_ord = int(np.argmax(rows[:, j])) if len(rows) else 0
                turn_removes.setdefault(t_ord, []).append(markers[j])
            plan = {}
            for t_ord, rem in turn_removes.items():
                if t_ord >= len(umsg):
                    continue
                mi = umsg[t_ord]
                ins = [sigma[m] for m in rem]
                jobs.append((di, mi))
                prompts.append(make_prompt(docs[di]['messages'][mi]['content'][:2000],
                                           rem, ins, cb))
                plan[mi] = {'removed': rem, 'inserted': ins}
            per_doc_plan.append(plan)

        print(f'  k={k}: {n:,} docs, {len(prompts):,} turns to rewrite '
              f'({len(prompts)/n:.2f}/doc)', flush=True)
        outs = run(prompts)

        mapped = [json.loads(json.dumps(c)) for c in docs]   # deep copy
        n_changed = 0
        for (di, mi), o in zip(jobs, outs):
            new = parse_reply(o)
            orig = docs[di]['messages'][mi]['content']
            if new and new != orig:
                mapped[di]['messages'][mi]['content'] = new
                n_changed += 1
        for di in range(n):
            c = mapped[di]
            c['mapping_attacked'] = True
            c['attacker_detected'] = [markers[j] for j in range(30) if fired[di, j]]
            c['attacker_plan'] = per_doc_plan[di]     # per message-index: removed/inserted
            c['pre_attack_user_turns'] = [docs[di]['messages'][i]['content']
                                          for i in user_msg_indices(docs[di])]

        p = out / f'mapped_k{k}_shard{a.shard_id:02d}.json'
        tmp = p.with_suffix('.tmp'); json.dump(mapped, open(tmp, 'w')); tmp.replace(p)
        print(f'  k={k}: {n_changed:,}/{len(prompts):,} turns changed '
              f'in {(time.time()-t0)/60:.1f} min -> {p.name}', flush=True)


if __name__ == '__main__':
    main()
