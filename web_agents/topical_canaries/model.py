"""The 28-label topical HTML detector.

Reconstructed from `best_model.pt`, whose parameter shapes pin the architecture:

    backbone      ModernBERT-base                       (768-dim)
    pool.V        Linear(768, 128)   \\  gated attention over chunks,
    pool.U        Linear(768, 128)   /   one branch per label
    pool.w        Linear(128, 28)
    heads.j       Linear(768,256) -> ReLU -> Dropout -> Linear(256,1),  j = 0..27

Documents are longer than one context, so each is split into chunks, every
chunk is encoded, and the chunk embeddings are pooled per label before hitting
that label's head. This is gated attention MIL (Ilse et al. 2018) in its
multi-branch form.

The chunking config is not recoverable from the weights. It was first searched
by `probe_config.py`, then confirmed against Ruby's `train_modernbert_chunks.py`
and `chunk_bert_dataset.py`. `test_matches_reference.py` holds this file to his
`eval_modernbert_chunks.py` output; run it after any change here.
"""
import math
import re

import torch
import torch.nn as nn
from transformers import ModernBertModel

import labels as L

DEFAULT_CHUNK_TOKENS = 8192
DEFAULT_MAX_CHUNKS = 6   # what training used; his evaluator defaults to 4
DEFAULT_CHUNK_EMBED = "cls"


AMP_OVERRIDE: torch.dtype | None = None


def amp_dtype(device: torch.device) -> torch.dtype:
    """bf16 where it's native; Turing has no bf16 units and crawls under it."""
    if AMP_OVERRIDE is not None:
        return AMP_OVERRIDE
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class BinaryHead(nn.Module):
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


class GatedAttentionPool(nn.Module):
    """Per-label gated attention over a document's chunk embeddings."""

    def __init__(self, hidden_size: int, attn_dim: int, num_labels: int):
        super().__init__()
        self.V = nn.Linear(hidden_size, attn_dim)
        self.U = nn.Linear(hidden_size, attn_dim)
        self.w = nn.Linear(attn_dim, num_labels)

    def forward(self, h, chunk_mask):
        """h: (B, C, H) chunk embeddings, chunk_mask: (B, C) bool -> (B, L, H)."""
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))  # (B, C, L)
        a = a.masked_fill(~chunk_mask[..., None], torch.finfo(a.dtype).min)
        alpha = a.softmax(dim=1)
        return torch.einsum("bcl,bch->blh", alpha, h)


class TopicalDetector(nn.Module):
    def __init__(self, num_labels: int = len(L.LABELS), attn_dim: int = 128):
        super().__init__()
        self.backbone = ModernBertModel.from_pretrained(
            L.MODEL_NAME, attn_implementation="sdpa"
        )
        h = self.backbone.config.hidden_size
        self.pool = GatedAttentionPool(h, attn_dim, num_labels)
        self.heads = nn.ModuleList([BinaryHead(h) for _ in range(num_labels)])

    def encode_chunks(self, input_ids, attention_mask, chunk_embed):
        """(N, T) token ids for N chunks -> (N, H) chunk embeddings."""
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        if chunk_embed == "cls":
            return hidden[:, 0, :]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)

    def forward_chunks(self, chunk_embeddings, chunk_mask):
        """(B, C, H) -> (B, num_labels) logits."""
        pooled = self.pool(chunk_embeddings, chunk_mask)  # (B, L, H)
        return torch.cat(
            [head(pooled[:, j, :]) for j, head in enumerate(self.heads)], dim=-1
        )


def load(device: torch.device, checkpoint=None) -> TopicalDetector:
    model = TopicalDetector().to(device)
    state = torch.load(checkpoint or L.CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


_NOISE = re.compile(
    r"<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>|<!--.*?-->",
    re.DOTALL | re.IGNORECASE,
)


def clean_html(html: str) -> str:
    """Drop script/style bodies and comments.

    Corpus pages are mostly minified JS and CSS, which crowds out the visible
    content inside the model's context. Only worth doing if the detector was
    trained on stripped input; probe_config.py --strip-html measures that.
    """
    return _NOISE.sub(" ", html)


def chunk_evenly(token_ids: list[int], max_length: int) -> list[list[int]]:
    """Fewest evenly-sized <= max_length windows.

    Verbatim from Ruby's `chunk_bert_dataset.py`. A 20k-token document becomes
    three balanced ~6.7k chunks, not 8192 + 8192 + 3616 — the model was trained
    on the balanced split, so the boundaries have to match.
    """
    total = len(token_ids)
    if total == 0:
        return [[]]
    n = max(1, math.ceil(total / max_length))
    size = math.ceil(total / n)
    return [token_ids[i : i + size] for i in range(0, total, size)]


def chunk_document(tokenizer, text: str, chunk_tokens: int, max_chunks: int):
    """Tokenize the whole document once, then split.

    Special tokens are added to the *document*, not to each chunk, so only the
    first chunk opens with [CLS] and only the last closes with [SEP]. That is
    what training did, and since the pool reads position 0 of every chunk as
    its embedding, re-adding [CLS] per chunk would feed the pool something the
    model never saw.
    """
    ids = tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"]
    chunks = chunk_evenly(ids, chunk_tokens)[:max_chunks]
    return chunks, [[1] * len(c) for c in chunks]


@torch.no_grad()
def score_document(model, tokenizer, text, device, chunk_tokens, max_chunks,
                   chunk_embed) -> torch.Tensor:
    """Sigmoid scores (num_labels,) for one document."""
    ids, mask = chunk_document(tokenizer, text or " ", chunk_tokens, max_chunks)
    width = max(len(x) for x in ids)
    pad = tokenizer.pad_token_id
    input_ids = torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=device)
    attn = torch.tensor([m + [0] * (width - len(m)) for m in mask], device=device)

    with torch.autocast(device_type=device.type, dtype=amp_dtype(device)):
        embeddings = model.encode_chunks(input_ids, attn, chunk_embed)
        chunk_mask = torch.ones(1, embeddings.shape[0], dtype=torch.bool, device=device)
        logits = model.forward_chunks(embeddings.unsqueeze(0), chunk_mask)
    return torch.sigmoid(logits.float())[0]
