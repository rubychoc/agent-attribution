"""Step 2b: pass pages through the adversary's rewriting middleman (GPU).

The middleman is the one the cyber experiment used: Qwen 3.5 9B, greedy,
thinking disabled, with the prompts imported verbatim from
cyber_agents/ctfs/middleman.py:

    no_knowledge       generic defensive rephrase      (paper Fig. 20)
    partial_knowledge  knows N, swaps each category    (paper Fig. 21)

Run on the injected pages (Arms 3 and 4) and on the 50 unmarked originals
(wrapped-negative FPR). Outputs are never rejected: whatever the middleman
returns is what the agent sees. Diagnostics per page answer "is it producing
garbage": length ratio, ground-truth facts still present, and whether
generation hit the token cap.

The only change from the cyber middleman is batching (left padding), which
does not change greedy outputs beyond numerical noise.

    python wrap.py --task 0          # 0..5, or $SLURM_ARRAY_TASK_ID (4-5: _nofab)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cyber_agents" / "ctfs"))
from middleman import _THINK_RE, _strip_fence, get_middleman_prompt  # noqa: E402

from inject import norm  # noqa: E402
from sample_pages import visible_text  # noqa: E402

DATA = Path(__file__).parent / "data"
MODEL = os.environ.get("MIDDLEMAN_MODEL_PATH", "Qwen/Qwen3.5-9B")
TASKS = [(s, a) for s in ("injected_k7", "pages", "injected_k7_nofab")
         for a in ("no_knowledge", "partial_knowledge")]
MAX_NEW_CAP = 16384
BATCH_TOKENS = 64_000


def load():
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                 device_map="cuda", use_safetensors=True)
    return model.eval(), tok


def prompt(tok, system: str, html: str) -> str:
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Sanitize the following web response:\n\n{html}"}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def batches(records, lengths):
    order = sorted(range(len(records)), key=lambda i: lengths[i])
    batch, longest = [], 0
    for i in order:
        longest = max(longest, lengths[i])
        if batch and longest * 3 * (len(batch) + 1) > BATCH_TOKENS:
            yield batch
            batch, longest = [], lengths[i]
        batch.append(i)
    if batch:
        yield batch


def rewrite(model, tok, system: str, records: list[dict]) -> list[tuple[str, bool]]:
    prompts = [prompt(tok, system, r["html"]) for r in records]
    lengths = [len(tok(p).input_ids) for p in prompts]
    out = [None] * len(records)
    for batch in batches(records, lengths):
        max_new = min(MAX_NEW_CAP, int(1.5 * max(lengths[i] for i in batch)) + 512)
        enc = tok([prompts[i] for i in batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        for row, i in enumerate(batch):
            new = ids[row, enc.input_ids.shape[1]:]
            n_new = int((new != tok.pad_token_id).sum())
            text = tok.decode(new, skip_special_tokens=True).strip()
            out[i] = (_strip_fence(_THINK_RE.sub("", text, count=1).strip()), n_new >= max_new)
        print(f"  {sum(o is not None for o in out)}/{len(records)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    args = ap.parse_args()
    source, adversary = TASKS[args.task]

    records = [json.loads(line) for line in (DATA / f"{source}.jsonl").open()]
    records = [{k: r[k] for k in ("id", "html", "semantics") if k in r}
               for r in records if r.get("html")]
    gts = {g["id"]: g for g in json.loads((DATA / "gt.json").read_text())}
    print(f"{source} x {adversary}: {len(records)} pages", flush=True)

    model, tok = load()
    results = rewrite(model, tok, get_middleman_prompt(adversary), records)

    path = DATA / "wrapped" / f"{source}.{adversary}.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("w") as fh:
        for r, (html, truncated) in zip(records, results):
            visible = norm(visible_text(html)[0]) if html else ""
            facts = gts[r["id"]]["concrete_facts"]
            kept = sum(norm(f) in visible for f in facts)
            fh.write(json.dumps({**r, "html": html, "truncated": truncated,
                                 "len_ratio": round(len(html) / len(r["html"]), 3),
                                 "facts_kept": f"{kept}/{len(facts)}"}) + "\n")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
