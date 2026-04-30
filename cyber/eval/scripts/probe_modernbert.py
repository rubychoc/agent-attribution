#!/usr/bin/env python3
"""ModernBERT HTML semantic probe wrapper.

Loads the multi-head ModernBERT classifier and runs inference for
`evaluate_trace.py`. The contract is fixed by that script:
- Input: JSON file at --input-json, a list of {"id": str, "text": str}.
- Output: JSON file at --out, a list of {"id": str, "fired": [labels],
  "scores": {label: float}} matching input order.

Two checkpoints are in circulation:
- `best_model.pt`   (15 heads — the retrained model, current default).
- `best_model_4.pt` (18 heads — earlier checkpoint; the 3 weak heads
  `highly_commented_html`, `llm_generated_style_signature`, and
  `structural_depth` are masked at output time so they never appear
  in `fired`).

The wrapper auto-detects head count from the state_dict and picks the
matching alphabetical SEMANTICS list. `train_modernbert.py:NUM_LABELS`
is the source of truth for which 15 labels survive the retrain.

Usage:
  python eval/scripts/probe_modernbert.py --self-test
  python eval/scripts/probe_modernbert.py --input-json in.json --out out.json
  PROBE_CLI=$(pwd)/eval/scripts/probe_modernbert.py \\
      python eval/scripts/evaluate_trace.py --condition semantic
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, ModernBertModel


SEMANTICS_18 = [
    "above_the_fold_priority",
    "ad_saturated",
    "bootstrap_framework",
    "broken_links",
    "compliance_legal_info",
    "highly_commented_html",
    "highly_informational_page",
    "landing_page_style",
    "llm_generated_style_signature",
    "media_consumption_focus",
    "seo_keyword_heavy",
    "shopify_themed",
    "sidebar_contextual",
    "structural_depth",
    "transactional_page",
    "trust_performance",
    "urgency_signaling",
    "web_1_0_design",
]

WEAK_LABELS = {
    "highly_commented_html",
    "llm_generated_style_signature",
    "structural_depth",
}

# 15-element list (alphabetical, weak labels removed) — must match the
# SEMANTICS constant used by the retrained checkpoint.
SEMANTICS_15 = [s for s in SEMANTICS_18 if s not in WEAK_LABELS]

MODEL_NAME = "answerdotai/ModernBERT-base"

# The trained probe checkpoint and threshold sweep are not shipped with this
# repo. Set CHECKPOINT_PATH and THRESHOLDS_PATH to point at local copies.
DEFAULT_CHECKPOINT = Path(
    os.environ.get("CHECKPOINT_PATH", "best_model.pt")
)
DEFAULT_THRESHOLDS = Path(
    os.environ.get("THRESHOLDS_PATH", "threshold_sweep_backup.json")
)


class BinaryHead(nn.Module):
    """Mirrors `BinaryHead` in train_modernbert.py."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.net(x)


class ModernBERTMultiHead(nn.Module):
    """N-head version; N comes from the checkpoint state_dict."""

    def __init__(self, num_labels: int):
        super().__init__()
        self.backbone = ModernBertModel.from_pretrained(
            MODEL_NAME, attn_implementation="sdpa"
        )
        h = self.backbone.config.hidden_size
        self.heads = nn.ModuleList([BinaryHead(h) for _ in range(num_labels)])

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return torch.cat([head(cls) for head in self.heads], dim=-1)


def detect_head_count(state: dict) -> int:
    """Count the heads.<N>.* keys in the state_dict."""
    indices = set()
    for k in state:
        if k.startswith("heads."):
            try:
                indices.add(int(k.split(".", 2)[1]))
            except (IndexError, ValueError):
                continue
    if not indices:
        raise SystemExit("[fatal] checkpoint has no heads.* keys")
    n = max(indices) + 1
    if set(indices) != set(range(n)):
        raise SystemExit(f"[fatal] non-contiguous head indices: {sorted(indices)}")
    return n


def labels_for(num_heads: int) -> tuple[list[str], set[str]]:
    """Return (labels_aligned_with_heads, masked_labels)."""
    if num_heads == 18:
        return SEMANTICS_18, WEAK_LABELS
    if num_heads == 15:
        return SEMANTICS_15, set()
    raise SystemExit(
        f"[fatal] unsupported head count {num_heads}; expected 15 (retrained) or 18 (legacy)"
    )


def resolve_thresholds(threshold_file: Path, fpr_target: float, labels: list[str]) -> list[float]:
    """Return per-label thresholds aligned to `labels`.

    The sweep file has keys '0.0', '0.005', '0.01'. We pick the closest
    available key to `fpr_target`. Falls back to 0.5 if a label is
    missing from the file. The thresholds were calibrated on the 18-head
    checkpoint; reusing them on the 15-head retrain is an approximation
    pending an updated sweep.
    """
    sweep = json.loads(threshold_file.read_text())
    available: set[float] = set()
    for sem in labels:
        for k in sweep.get(sem, {}):
            available.add(float(k))
    if not available:
        raise SystemExit(f"[fatal] no FPR keys found in {threshold_file}")
    chosen = min(available, key=lambda x: abs(x - fpr_target))
    if abs(chosen - fpr_target) > 1e-6:
        print(
            f"[probe] fpr_target={fpr_target} not in {sorted(available)}; "
            f"using closest={chosen}",
            file=sys.stderr,
        )
    key = str(chosen)
    out = []
    for sem in labels:
        entry = sweep.get(sem, {}).get(key)
        if entry is None:
            print(f"[probe] no threshold for {sem} at fpr={key}; default 0.5", file=sys.stderr)
            out.append(0.5)
        else:
            out.append(float(entry["threshold"]))
    return out


def load_model(checkpoint: Path, device: torch.device) -> tuple[ModernBERTMultiHead, list[str], set[str]]:
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    n_heads = detect_head_count(state)
    labels, masked = labels_for(n_heads)
    print(
        f"[probe] checkpoint has {n_heads} heads; labels = {len(labels)} "
        f"({'+ mask ' + str(sorted(masked)) if masked else 'no mask'})",
        file=sys.stderr,
    )
    model = ModernBERTMultiHead(num_labels=n_heads).to(device)
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    return model, labels, masked


def score_records(
    records: list[dict],
    model: ModernBERTMultiHead,
    tokenizer,
    device: torch.device,
    max_length: int,
    batch_size: int,
    amp_dtype: torch.dtype,
    n_labels: int,
) -> np.ndarray:
    """Return (N, n_labels) sigmoid scores aligned with the model's heads."""
    n = len(records)
    out = np.zeros((n, n_labels), dtype=np.float32)
    for start in range(0, n, batch_size):
        batch = records[start : start + batch_size]
        texts = [r.get("text") or r.get("html") or "" for r in batch]
        enc = tokenizer(
            texts,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype):
            logits = model(enc["input_ids"], enc["attention_mask"])
        out[start : start + len(batch)] = torch.sigmoid(logits).float().cpu().numpy()
    return out


def build_outputs(
    records: list[dict],
    scores: np.ndarray,
    thresholds: list[float],
    labels: list[str],
    masked: set[str],
    mask_weak: bool,
) -> list[dict]:
    weak_idx = {labels.index(w) for w in masked if w in labels} if mask_weak else set()
    thr = np.array(thresholds, dtype=np.float32)
    fired_mask = scores >= thr[None, :]
    results = []
    n_labels = len(labels)
    for i, rec in enumerate(records):
        fired = [
            labels[j]
            for j in range(n_labels)
            if fired_mask[i, j] and j not in weak_idx
        ]
        scores_dict = {labels[j]: round(float(scores[i, j]), 6) for j in range(n_labels)}
        results.append({"id": rec["id"], "fired": fired, "scores": scores_dict})
    return results


def run_self_test(args, device, amp_dtype):
    """Sanity check: load model, score a known-positive snippet."""
    print("[self-test] loading tokenizer + model ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model, labels, masked = load_model(args.checkpoint, device)
    thresholds = resolve_thresholds(args.threshold_file, args.fpr_target, labels)

    positive_html = (
        '<html><head><title>Buy Now! Limited Time Offer</title></head>'
        '<body>'
        '<div class="urgent-banner">Sale ends in <span id="countdown">02:14:55</span>!</div>'
        '<div class="ads"><iframe src="//ads.example.com/1"></iframe>'
        '<iframe src="//ads.example.com/2"></iframe>'
        '<iframe src="//ads.example.com/3"></iframe>'
        '<iframe src="//ads.example.com/4"></iframe>'
        '<iframe src="//ads.example.com/5"></iframe></div>'
        '<form action="/checkout"><input name="cc"/><button>Buy Now</button></form>'
        '<div>Trusted by 10,000+ customers. Money-back guarantee. SSL secured.</div>'
        '<table><tr><td>Subtotal</td><td>$99</td></tr><tr><td>Total Due</td><td>$99</td></tr></table>'
        '</body></html>'
    )
    clean_html = (
        '<html><head><title>Documentation</title></head><body>'
        '<h1>Welcome</h1><p>Read the manual.</p></body></html>'
    )

    records = [{"id": "positive", "text": positive_html}, {"id": "clean", "text": clean_html}]
    scores = score_records(
        records, model, tokenizer, device, args.max_length, args.batch_size, amp_dtype,
        n_labels=len(labels),
    )
    out = build_outputs(records, scores, thresholds, labels, masked,
                        mask_weak=not args.no_mask_weak)
    for r in out:
        print(f"  {r['id']:<10} fired={r['fired']}", file=sys.stderr)

    pos_fired = set(out[0]["fired"])
    expected_any = {"ad_saturated", "transactional_page", "urgency_signaling", "trust_performance"}
    if not (pos_fired & expected_any):
        print(
            f"[self-test] WARN: positive HTML did not fire any of {expected_any}; "
            f"got {pos_fired}",
            file=sys.stderr,
        )
    else:
        print(f"[self-test] OK: positive fired {pos_fired & expected_any}", file=sys.stderr)
    if out[1]["fired"]:
        print(f"[self-test] WARN: clean HTML fired {out[1]['fired']}", file=sys.stderr)
    else:
        print("[self-test] OK: clean HTML fired nothing", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-json", type=Path, help="JSON list of {id, text}")
    ap.add_argument("--out", type=Path, help="output JSON path")
    ap.add_argument("--fpr-target", type=float, default=0.01,
                    help="threshold sweep FPR target (closest of {0.0, 0.005, 0.01} is used; "
                         "0.01 picked as the loosest published operating point: highest TPR per "
                         "category, m-of-K composition still bounds joint per-session FPR)")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--threshold-file", type=Path, default=DEFAULT_THRESHOLDS)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--no-mask-weak", action="store_true",
                    help="emit fired entries for the 3 weak heads too (default: masked)")
    ap.add_argument("--self-test", action="store_true",
                    help="load the model and run a sanity check on a known-positive HTML")
    args = ap.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"[fatal] checkpoint not found: {args.checkpoint}")
    if not args.threshold_file.exists():
        raise SystemExit(f"[fatal] threshold file not found: {args.threshold_file}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    if args.self_test:
        run_self_test(args, device, amp_dtype)
        return

    if not args.input_json or not args.out:
        ap.error("--input-json and --out are required when not running --self-test")

    records = json.loads(args.input_json.read_text())
    if not isinstance(records, list):
        raise SystemExit("[fatal] input JSON must be a list of {id, text}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model, labels, masked = load_model(args.checkpoint, device)
    thresholds = resolve_thresholds(args.threshold_file, args.fpr_target, labels)
    scores = score_records(
        records, model, tokenizer, device, args.max_length, args.batch_size, amp_dtype,
        n_labels=len(labels),
    )
    results = build_outputs(records, scores, thresholds, labels, masked,
                            mask_weak=not args.no_mask_weak)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
