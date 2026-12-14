"""From a dream report to the report target the reader works in. Mirrors the research recipe exactly
(build_corpus_clean_targets.py and the target definition of the native study):

report -> sentences packed into pieces of <= 70 tokens -> M-CLIP (XLM-RoBERTa large mapped to CLIP ViT-L/14 text space;
weights stored in half precision, run in single precision on the CPU) -> unit vectors averaged with token-count weights
-> fixed linear bridge into the image-embedding space -> relative to a fixed offset -> 768-d target; its projection on the
two fixed scene directions gives the two scene coordinates.

Reports are used in their original language; nothing is translated. The shipped targets were computed from the dream
account only (a blinded pass removed text that was not about the dream; for the headband reports it kept a median 99 % of
the words). Give the dream account only."""
import numpy as np

from . import _text
from .assets import filters

REPO = _text.MClipL14.REPO
FILES = ["config.json", "pytorch_model.bin", "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)   # as the research target definition


def ensure_encoder():
    """Download the text encoder (about 2.2 GB) into the Hugging Face cache if it is not there yet."""
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(REPO, allow_patterns=FILES, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet (or incomplete): fetch it
        snapshot_download(REPO, allow_patterns=FILES)


class ReportEncoder:
    def __init__(self, device="cpu"):
        ensure_encoder()
        self.enc = _text.MClipL14(device=device)
        self.enc.model = self.enc.model.float()   # the research targets were computed this way: half-precision weights, single-precision run
        self.F = filters()

    def embed(self, text):
        """The M-CLIP embedding of one report: chunk vectors averaged with token-count weights."""
        tok = self.enc.tok
        parts = _text.chunks(text, tok) or [text]
        e = _text.unit(self.enc.encode(parts))
        w = np.array([len(tok(p, add_special_tokens=False)["input_ids"]) for p in parts], np.float32)
        return _text.unit((e * w[:, None]).sum(0))

    def target(self, texts):
        """-> (targets [n, 768], scene coordinates [n, 2])."""
        y = np.stack([self.embed(t) for t in texts]).astype(np.float32).astype(float)
        b = self.F["bridge"]
        image = b["my"] + (y - b["mx"]) @ b["W"]
        t = _unit(_unit(image) - self.F["offset"])
        return t, t @ self.F["axes"]
