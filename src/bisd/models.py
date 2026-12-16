"""Encoders, projectors and predictors for multimodal JEPAs.

Every encoder ends with a linear layer (required by the shared/private
coordinate split, Sec. 4). Projectors start with Linear -> BatchNorm, as in
LeJEPA / LeWorldModel.
"""
from __future__ import annotations

import math

import torch
from torch import nn


# ----------------------------------------------------------------------------- blocks
class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x, key_padding_mask=None):
        h = self.n1(x)
        x = x + self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class ViTEncoder(nn.Module):
    """ViT over 2-D inputs: images (C,H,W) or log-mel spectrograms (1,F,T)."""

    def __init__(self, in_ch=3, img=(224, 224), patch=16, dim=768, depth=12, heads=12, out_dim=None):
        super().__init__()
        self.patch = nn.Conv2d(in_ch, dim, patch, patch)
        n = (img[0] // patch) * (img[1] // patch)
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out_dim or dim)  # final affine layer
        self.out_dim = out_dim or dim

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x).mean(1))


class TextEncoder(nn.Module):
    """CLIP-style text Transformer (12 layers, width 512 at full scale)."""

    def __init__(self, vocab=49408, ctx=77, dim=512, depth=12, heads=8, out_dim=768):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.zeros(1, ctx, dim))
        nn.init.normal_(self.pos, std=0.01)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out_dim)
        self.out_dim = out_dim

    def forward(self, ids):
        pad = ids == 0
        x = self.tok(ids) + self.pos[:, : ids.shape[1]]
        for b in self.blocks:
            x = b(x, key_padding_mask=pad)
        x = self.norm(x)
        keep = (~pad).float().unsqueeze(-1)
        return self.head((x * keep).sum(1) / keep.sum(1).clamp(min=1.0))


class MLPEncoder(nn.Module):
    """Vector modalities (proprioception, synthetic pilot)."""

    def __init__(self, in_dim, hidden=256, depth=3, out_dim=192):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


def build_encoder(cfg: dict) -> nn.Module:
    kind = cfg["type"]
    args = {k: v for k, v in cfg.items() if k != "type"}
    if "img" in args:
        args["img"] = tuple(args["img"])
    return {"vit": ViTEncoder, "text": TextEncoder, "mlp": MLPEncoder}[kind](**args)


# ----------------------------------------------------------------------------- heads
class Projector(nn.Module):
    """Linear -> BN -> GELU -> Linear."""

    def __init__(self, in_dim, hidden=2048, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
                                 nn.Linear(hidden, out_dim))

    def forward(self, h):
        return self.net(h)


class Predictor(nn.Module):
    """Two-layer MLP predictor (intra-modal view predictor or cross-modal g_{m->n})."""

    def __init__(self, dim, hidden=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, z):
        return self.net(z)


class MultimodalJEPA(nn.Module):
    """Per-modality encoders with a coordinate-level shared/private split.

    split_ratio=None disables the split (single projector per modality), which is
    the configuration used by the Joint-SIGReg / Joint-VICReg baselines.
    """

    def __init__(self, encoders: dict, proj_hidden=2048, proj_dim=512, split_ratio: float | None = 0.5,
                 pred_hidden=1024, pairs=()):
        super().__init__()
        self.modalities = list(encoders)
        self.encoders = nn.ModuleDict({m: build_encoder(c) for m, c in encoders.items()})
        self.split_ratio = split_ratio
        self.d_sh, self.proj = {}, nn.ModuleDict()
        for m, enc in self.encoders.items():
            d = enc.out_dim
            if split_ratio is None:
                self.d_sh[m] = d
                self.proj[m] = Projector(d, proj_hidden, proj_dim)
            else:
                d_sh = max(1, min(d - 1, math.ceil(split_ratio * d)))
                self.d_sh[m] = d_sh
                self.proj[m + "_sh"] = Projector(d_sh, proj_hidden, proj_dim // 2)
                self.proj[m + "_pr"] = Projector(d - d_sh, proj_hidden, proj_dim // 2)
        zdim = proj_dim if split_ratio is None else proj_dim // 2
        self.cross = nn.ModuleDict({f"{a}->{b}": Predictor(zdim, pred_hidden) for a, b in pairs})

    def encode(self, m, x):
        return self.encoders[m](x)

    def split(self, m, h):
        if self.split_ratio is None:
            return h, None
        return h[:, : self.d_sh[m]], h[:, self.d_sh[m]:]

    def project(self, m, h):
        h_sh, h_pr = self.split(m, h)
        if self.split_ratio is None:
            return {"h": h, "h_sh": h, "h_pr": None, "z_sh": self.proj[m](h), "z_pr": None}
        return {"h": h, "h_sh": h_sh, "h_pr": h_pr,
                "z_sh": self.proj[m + "_sh"](h_sh), "z_pr": self.proj[m + "_pr"](h_pr)}
