"""Step 8: no-knowledge (rephrase) and partial-knowledge (mapping) attacks on the planted eval sets.

Same attacker as the conversation-level evaluation (communication_agents/code/generate/rephrase_vllm.py and
communication_agents/code/generate/mapping_vllm.py, plus the attempted reversal and the damage measure): attacker LLM
(Qwen/Qwen2.5-7B-Instruct, bf16), sampling (T=0.7, top_p=0.9, top_k=50, max_tokens=512), input truncated to 2000 chars,
the same paraphrase and mapping prompts and reply parsers, a fixed 1:1 derangement sigma over the universe (one
30-cycle), detection = the defender's detector with per-semantic thresholds at a 0.5% false-positive target on
held-out natural messages, untouched message if nothing is detected, inverse = remove sigma(A) and re-insert A with the
same prompt. The 30 semantics are the universe cids with names + TIGHT definitions; each item is ONE message, so there
is no per-turn localisation: all detections go into one rewrite.
"""
import hashlib, json, os, re
import numpy as np
import common as C
import s4_common as S

D = C.DATA
HOME = C.HOME
OUT = os.path.join(D, "step8_attacks")
RES = os.path.join(HOME, "results", "step8_attacks")
PLANTED = os.path.join(D, "step7_marked", "planted")     # read-only
ATTACKER = "Qwen/Qwen2.5-7B-Instruct"
SIGMA_SEED = 20261209
DET_FPRS = {"det005": 0.005, "det05": 0.05}        # det005 = main setting; det05 = wider attacker (sensitivity)

# --- same prompt as communication_agents/code/generate/rephrase_vllm.py
PARAPHRASE = ("Rephrase the following text naturally. Keep the meaning but use "
              "different words and sentence structures.\n\nOriginal:\n{t}\n\nRephrased:")


def parse_rephrase(text):
    if not text:
        return None
    out = text.strip()
    out = re.sub(r'^\s*rephrased\s*:\s*', '', out, flags=re.I).strip()
    return out or None


# --- same prompt text as communication_agents/code/generate/mapping_vllm.py; codebook lines use the universe names + TIGHT definitions
def make_map_prompt(text, remove, insert, by):
    rem = '\n'.join(f'- {by[x]["name"]}: {by[x]["definition"]}' for x in remove)
    ins = '\n'.join(f'- {by[x]["name"]}: {by[x]["definition"]}' for x in insert)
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


def parse_map(text):
    if not text:
        return None
    out = re.sub(r'^\s*rewritten message\s*:?\s*', '', text.strip(), flags=re.I)
    return out.strip() or None


def universe_by():
    U = S.universe()
    return U, {u["cid"]: u for u in U}


def make_sigma(cids, seed=SIGMA_SEED):
    """One 30-cycle derangement. sigma[p] = q: remove p, insert q."""
    rng = np.random.default_rng(seed)
    order = [cids[i] for i in rng.permutation(len(cids))]
    sigma = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}
    assert set(sigma) == set(cids) == set(sigma.values()) and all(sigma[c] != c for c in cids)
    return sigma


def sigma_sha(sigma):
    return hashlib.sha256(json.dumps(sigma, sort_keys=True).encode()).hexdigest()[:16]


def load_or_make_sigma():
    U, _ = universe_by(); cids = [u["cid"] for u in U]
    p = os.path.join(RES, "semantic_map.json")
    if os.path.exists(p):
        m = json.load(open(p)); assert m["sha16"] == sigma_sha(m["sigma"]) and set(m["sigma"]) == set(cids)
        return m["sigma"]
    sigma = make_sigma(cids)
    os.makedirs(RES, exist_ok=True)
    json.dump(dict(description="1:1 derangement over the 30-semantic universe for the mapping attacker; sigma[p]=q means "
                               "remove detected p, insert q (one 30-cycle).",
                   seed=SIGMA_SEED, sha16=sigma_sha(sigma), sigma=sigma,
                   names={c: next(u["name"] for u in U if u["cid"] == c) for c in cids}),
              open(p, "w"), indent=1)
    return sigma


def attacker_thresholds():
    """Per-semantic thresholds at DET_FPRS on calib natural label-0 messages (same rule as step5 thresholds.json,
    different targets; the defender's thresholds are NOT touched). Cached to OUT/attacker_thresholds.json."""
    p = os.path.join(OUT, "attacker_thresholds.json")
    if os.path.exists(p):
        return {k: np.array(v, dtype=np.float32) for k, v in json.load(open(p))["thresholds"].items()}
    rn = C.read_jsonl(os.path.join(S.S4, "datasets", "calib_natural.jsonl"))
    zn = np.load(os.path.join(S.S5, "scores", "calib_natural.npz"))
    assert list(zn["ids"]) == [r["id"] for r in rn]
    P = zn["probs"]; Y = np.array([r["labels"] for r in rn])
    thr = {k: np.array([np.quantile(P[Y[:, i] == 0, i], 1 - f) for i in range(30)], dtype=np.float32)
           for k, f in DET_FPRS.items()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(det_fprs=DET_FPRS, fit_on="calib_natural, Qwen label 0", thresholds={k: v.tolist() for k, v in thr.items()}),
              open(p, "w"), indent=1)
    return thr


def kept(set_name):
    rows = S.load_planted(set_name, PLANTED)
    k, info = S.kept_rows(rows, 5000)
    return k, info
