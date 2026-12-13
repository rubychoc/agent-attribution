#!/usr/bin/env python
"""Score the k=9 conversations (30 semantics) with the 30-head ModernBERT detector of communication_agents/messages.

Every USER turn is scored; docmax = max over the conversation's user turns per semantic. Writes the .npz schema of the
conversation-level evaluation (docmax, key_index), so its evaluation definitions apply.
  --what seeded|rephrased --shard t   (t = 0..35, the 36 slices of the 180,000 base conversations)
  --what clean --shard s              (s = clean base file index 0..19, nothing inserted)
"""
import argparse, json, os, sys
import numpy as np
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]   # repository root
HERE = Path(__file__).resolve().parents[1]        # llm_check/<domain>
sys.path.insert(0, str(REPO_ROOT / "communication_agents" / "messages" / "code"))

O = os.environ.get("LLMC_WORK", str(HERE / "workdir"))
BASE = os.environ.get("COMM_CONV_DATA", str(REPO_ROOT / "communication_agents" / "data")) + "/base/shards"


def user_texts(c):
    return [m["content"] for m in c["messages"] if m.get("role") == "user"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=["seeded", "rephrased", "mapped", "mapped2", "unmapped", "clean"])
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--root", default=O)
    a = ap.parse_args()
    if a.what == "clean":
        src = f"{BASE}/benign_v2_shard{a.shard:03d}.json"; dst = f"{a.root}/scores/clean_shard{a.shard:03d}.npz"
    elif a.what == "seeded":
        src = f"{a.root}/texts/seeded_k9_shard{a.shard:02d}.json"; dst = f"{a.root}/scores/seeded_k9_shard{a.shard:02d}.npz"
    elif a.what == "unmapped":
        src = f"{a.root}/unmapped/mapped_k9_shard{a.shard:02d}.json"; dst = f"{a.root}/scores/unmapped_k9_shard{a.shard:02d}.npz"
    elif a.what == "mapped2":
        src = f"{a.root}/mapped2/mapped2_k9_shard{a.shard:02d}.json"; dst = f"{a.root}/scores/mapped2_k9_shard{a.shard:02d}.npz"
    elif a.what == "mapped":
        src = f"{a.root}/mapped/mapped_k9_shard{a.shard:02d}.json"; dst = f"{a.root}/scores/mapped_k9_shard{a.shard:02d}.npz"
    else:
        src = f"{a.root}/rephrased/rephrased_k9_shard{a.shard:02d}.json"; dst = f"{a.root}/scores/rephrased_k9_shard{a.shard:02d}.npz"
    if os.path.exists(dst):
        print(f"[score] {dst} exists, skip"); return
    import common as C
    from s7_detector import score
    mp = json.load(open(os.path.join(C.DATA, "step5/best_run.json")))["run_dir"] + "/best"
    docs = json.load(open(src))
    T = [user_texts(c) for c in docs]
    keep = [i for i, t in enumerate(T) if t]
    flat = [x for i in keep for x in T[i]]
    P = score(flat, mp, "cuda")
    off = np.cumsum([0] + [len(T[i]) for i in keep])
    D = np.stack([P[off[j]:off[j + 1]].max(0) for j in range(len(keep))]).astype(np.float32)
    extra = {}
    if a.what != "clean":
        kt = json.load(open(HERE / "keys" / "keys_k9.json"))
        PL = np.zeros((len(keep), 30), bool)
        for r, i in enumerate(keep): PL[r, kt["keys"][docs[i]["key_index"]]] = True
        extra = dict(key_index=np.array([docs[i]["key_index"] for i in keep], np.int64),
                     n_applied=np.array([docs[i]["n_markers_applied"] for i in keep], np.int16),
                     base_ids=np.array([str(docs[i]["base_id"]) for i in keep]),
                     planted=PL)
    else:
        extra = dict(base_ids=np.array([str(docs[i].get("id")) for i in keep]))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst[:-4] + ".tmp.npz"
    np.savez(tmp, docmax=D, model=mp, turnprobs=P.astype(np.float16), turn_offsets=off, **extra)  # per-turn rows for the mapping attack
    os.replace(tmp, dst)
    print(f"[score] {a.what} {a.shard}: {len(keep)} conversations, {len(flat)} user turns -> {dst}", flush=True)


if __name__ == "__main__":
    main()
