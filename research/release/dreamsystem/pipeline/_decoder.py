"""Vendored from the research repository by scripts/build_release_pipeline.py - do not edit here.
Source: sparsedream.exploration.si_models (ReveEncoder, reve_positions), scripts/explore/e83_unified_l14.py (Head)"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ASSETS = {}  # 'reve_config' and 'positions' paths, set by dreamsystem.pipeline.assets.configure


def reve_positions(names):
    """[C, 3] electrode coordinates from the REVE position bank; a bipolar 'A-B' derivation
    is placed at the midpoint of its two electrodes."""
    import json

    with open(ASSETS["positions"]) as fh:
        bank = {k.casefold(): v for k, v in json.load(fh).items()}
    out = []
    for n in names:
        key = n.replace("EEG ", "").strip().casefold()
        if key in bank:
            out.append(bank[key])
        elif "-" in key and all(part in bank for part in key.split("-")):
            a, b = key.split("-")
            out.append([(x + y) / 2 for x, y in zip(bank[a], bank[b])])
        else:
            raise KeyError(f"No REVE position for channel {n!r}.")
    return torch.tensor(out, dtype=torch.float32)


class ReveEncoder(nn.Module):
    """Pretrained REVE-large (60k h, 25k subjects), any montage via 3-D electrode positions.

    Input [B, C, T] at 100 Hz (upsampled to REVE's 200 Hz) with positions [C, 3]. The
    encoder features [B, C, patches, 1216] are pooled by REVE's pretrained query token
    (attention over all channel-patch tokens) plus their mean. Only the top
    ``trainable_layers`` transformer layers and the query token are fine-tuned.
    """

    def __init__(self, positions, seconds=2, trainable_layers=8):
        super().__init__()
        import json

        from braindecode.models import REVE

        with open(ASSETS["reve_config"]) as fh:
            cfg = json.load(fh)
        keys = ("embed_dim", "depth", "heads", "head_dim", "mlp_dim_ratio", "use_geglu", "freqs", "patch_size",
                "patch_overlap")
        self.backbone = REVE(n_outputs=1, n_chans=len(positions), n_times=seconds * 200, sfreq=200,
                             attention_pooling=True, **{k: cfg[k] for k in keys})
        # the pretrained REVE weights are not loaded here: every decoder checkpoint carries the full fine-tuned state
        self.register_buffer("pos", positions)
        self.seconds, self.dim = seconds, cfg["embed_dim"]
        self.out_dim = 2 * self.dim
        depth = cfg["depth"]
        for name, param in self.backbone.named_parameters():
            layer = int(name.split(".")[2]) if name.startswith("transformer.layers.") else -1
            param.requires_grad = layer >= depth - trainable_layers or name == "cls_query_token"

    def forward(self, x, pos=None):
        x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
        pad = self.seconds * 200 - x.shape[-1]
        if pad > 0:
            x = F.pad(x, (0, pad))
        pos = (self.pos if pos is None else pos).to(x.device)
        h = self.backbone(x, pos=pos.unsqueeze(0).expand(len(x), -1, -1), return_features=True)["features"]
        tokens = h.flatten(1, 2)  # [B, C * patches, D]
        query = self.backbone.cls_query_token.reshape(1, 1, -1).to(tokens.dtype)
        att = torch.softmax((tokens @ query.transpose(1, 2)).squeeze(-1) / self.dim ** 0.5, dim=-1)
        return torch.cat([(att.unsqueeze(-1) * tokens).sum(1), tokens.mean(1)], dim=-1)


class Head(nn.Module):
    def __init__(self, in_dim, dim, hidden=1024):
        super().__init__()
        self.lin = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, dim),
        )
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(1 / 0.07))))
        # report adapter (E84): low-rank residual on the shared output, the only part reports may train
        self.down, self.up = nn.Linear(dim, 16, bias=False), nn.Linear(16, dim, bias=False)
        nn.init.zeros_(self.up.weight)
        self.adapt_log_scale = nn.Parameter(
            torch.tensor(float(np.log(1 / 0.07)))
        )  # reports' own temperature
        self.adapt = False

    def base(self, h):
        return F.normalize(self.lin(h) + self.mlp(h), dim=-1)

    def adapted(self, z):
        return F.normalize(z + self.up(self.down(z)), dim=-1)

    def forward(self, h):
        z = self.base(h)
        return self.adapted(z) if self.adapt else z

    def logits(self, z, t):
        return z @ t.T * self.log_scale.exp().clamp(max=100)
