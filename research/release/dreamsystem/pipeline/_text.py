"""Vendored from the research repository by scripts/build_release_pipeline.py - do not edit here.
Source: sparsedream.unified.sources (MClipL14, unit), scripts/explore/e05_dream_zero_shot.py (chunks)"""
from pathlib import Path

import numpy as np
import torch


def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def chunks(text, tokenizer, limit=70):
    """Sentences packed greedily into pieces of <= limit tokens (CLIP text was trained on
    <= 77-token captions); an over-long sentence is split by words."""
    import re

    def n(t):
        return len(tokenizer(t, add_special_tokens=False)["input_ids"])

    pieces = []
    for sentence in (s for s in re.split(r"(?<=[.!?;])\s+", text.strip()) if s):
        if n(sentence) <= limit:
            pieces.append(sentence)
            continue
        part = []
        for word in sentence.split():
            if part and n(" ".join(part + [word])) > limit:
                pieces.append(" ".join(part))
                part = []
            part.append(word)
        if part:
            pieces.append(" ".join(part))
    out, current = [], ""
    for piece in pieces:
        joined = f"{current} {piece}".strip()
        if current and n(joined) > limit:
            out.append(current)
            current = piece
        else:
            current = joined
    return out + ([current] if current else [])


class MClipL14:
    """M-CLIP XLM-Roberta-Large-Vit-L-14: XLM-R large, mean-pooled, linear map into CLIP ViT-L/14 text space."""

    REPO = "M-CLIP/XLM-Roberta-Large-Vit-L-14"

    def __init__(self, device="cuda"):
        from huggingface_hub import constants
        from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

        cache = Path(constants.HF_HUB_CACHE) / ("models--" + self.REPO.replace("/", "--")) / "snapshots"
        path = next(cache.iterdir())  # PyTorch weights only (the TF weights were never fetched)
        self.tok = AutoTokenizer.from_pretrained(path)
        state = torch.load(path / "pytorch_model.bin", map_location="cpu")
        cfg = XLMRobertaConfig(vocab_size=250002, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                               intermediate_size=4096, max_position_embeddings=514, type_vocab_size=1,
                               layer_norm_eps=1e-5)
        self.model = XLMRobertaModel(cfg)
        body = {k[len("transformer."):]: v for k, v in state.items() if k.startswith("transformer.") and "position_ids" not in k}
        missing, unexpected = self.model.load_state_dict(body, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.model = self.model.eval().half().to(device)
        w, b = state["LinearTransformation.weight"], state["LinearTransformation.bias"]
        self.lin = torch.nn.Linear(w.shape[1], w.shape[0]).to(device)
        self.lin.weight.data, self.lin.bias.data = w.float().to(device), b.float().to(device)
        self.device = device

    @torch.no_grad()
    def encode(self, texts):
        out = []
        for i in range(0, len(texts), 16):
            t = self.tok(texts[i:i + 16], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            h = self.model(**t).last_hidden_state
            m = t["attention_mask"].unsqueeze(-1).float()
            out.append(self.lin((h.float() * m).sum(1) / m.sum(1)).cpu().numpy())
        return np.concatenate(out)
