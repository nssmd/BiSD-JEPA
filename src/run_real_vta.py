"""Real-data Multimodal JEPA experimental suite on Flickr8k + ESC-50 + STS-B + CIFAR-100.

Runs end-to-end training and evaluation of BiSD-JEPA and 8 same-information baselines:
  unimodal_lejepa, unimodal_sadl, joint_sigreg, joint_vicreg, sadl_cross,
  vl_jepa_ema, clip, ar_vlm, bisd
Plus modality ladder, multimodal scaling laws, ablations, and hyperparameter sweeps.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bisd import metrics as M
from bisd import readouts as R
from bisd.losses import BiSDLoss, LossConfig, calib, decorrelation, vicreg_terms, view_prediction
from bisd.models import Block, MultimodalJEPA, Projector, Predictor, TextEncoder, ViTEncoder
from bisd.sigreg import SIGReg

DATA_DIR = Path("/mnt/data/zimo/bisd_jepa_exp/data")
PROC_DIR = DATA_DIR / "processed"


# --------------------------------------------------------------------------- GPU augmentations
def aug_image_batch(x_u8: torch.Tensor) -> torch.Tensor:
    """Fast vectorized GPU image augmentation from uint8 (B,3,128,128) -> float32 normalized."""
    x = x_u8.float() / 255.0
    B, C, H, W = x.shape
    # Random crop & resize via affine grid (scale 0.55..1.0, shift +-0.12)
    scale = torch.empty(B, device=x.device).uniform_(0.55, 1.0)
    tx = (1.0 - scale) * torch.empty(B, device=x.device).uniform_(-0.9, 0.9)
    ty = (1.0 - scale) * torch.empty(B, device=x.device).uniform_(-0.9, 0.9)
    flip = torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = scale * flip
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # Brightness / contrast jitter
    br = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    ct = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - mean) * ct + mean * br).clamp(0.0, 1.0)
    # Standard ImageNet normalization
    mu = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mu) / sd


def norm_image_batch(x_u8: torch.Tensor) -> torch.Tensor:
    x = x_u8.float() / 255.0
    mu = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mu) / sd


def aug_text_batch(ids: torch.Tensor, drop_p: float = 0.10) -> torch.Tensor:
    """Light random token dropout to <unk>=1 (keeping <pad>=0, <bos>=2, <eos>=3)."""
    out = ids.clone()
    mask = (torch.rand_like(out.float()) < drop_p) & (out > 3)
    out[mask] = 1
    return out


def aug_audio_batch(mels: torch.Tensor) -> torch.Tensor:
    """Fast GPU SpecAugment (freq + time masking + light Gaussian noise) on (B,1,64,128)."""
    x = mels.float().clone()
    B, _, Fdim, Tdim = x.shape
    for _ in range(2):
        f0 = torch.randint(0, Fdim - 8, (B,), device=x.device)
        fw = torch.randint(2, 9, (B,), device=x.device)
        f_idx = torch.arange(Fdim, device=x.device).view(1, 1, Fdim, 1)
        m = (f_idx >= f0.view(B, 1, 1, 1)) & (f_idx < (f0 + fw).view(B, 1, 1, 1))
        x = x.masked_fill(m, 0.0)
        t0 = torch.randint(0, Tdim - 16, (B,), device=x.device)
        tw = torch.randint(4, 17, (B,), device=x.device)
        t_idx = torch.arange(Tdim, device=x.device).view(1, 1, 1, Tdim)
        m2 = (t_idx >= t0.view(B, 1, 1, 1)) & (t_idx < (t0 + tw).view(B, 1, 1, 1))
        x = x.masked_fill(m2, 0.0)
    x = x + 0.05 * torch.randn_like(x)
    return x


# --------------------------------------------------------------------------- Flexible ViT (rect patches)
class PatchViTEncoder(nn.Module):
    def __init__(self, in_ch=3, img=(128, 128), patch=(16, 16), dim=256, depth=4, heads=4, out_dim=None):
        super().__init__()
        p = (patch, patch) if isinstance(patch, int) else tuple(patch)
        self.patch = nn.Conv2d(in_ch, dim, kernel_size=p, stride=p)
        n = (img[0] // p[0]) * (img[1] // p[1])
        self.pos = nn.Parameter(torch.zeros(1, n, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out_dim or dim)
        self.out_dim = out_dim or dim

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x).mean(1))


class RealMultimodalJEPA(nn.Module):
    """Exact BiSD-JEPA / baseline container supporting V (128x128), T (ctx=32), A (64x128)."""

    def __init__(self, modalities, dim=256, depth=4, heads=4, vocab=8192, ctx=32,
                 proj_hidden=1024, proj_dim=256, split_ratio=0.5, pred_hidden=512, pairs=()):
        super().__init__()
        self.modalities = list(modalities)
        encs = {}
        if "V" in modalities:
            encs["V"] = PatchViTEncoder(3, (128, 128), (16, 16), dim=dim, depth=depth, heads=heads, out_dim=dim)
        if "T" in modalities:
            encs["T"] = TextEncoder(vocab=vocab, ctx=ctx, dim=dim, depth=depth, heads=heads, out_dim=dim)
        if "A" in modalities:
            encs["A"] = PatchViTEncoder(1, (64, 128), (8, 16), dim=dim, depth=depth, heads=heads, out_dim=dim)
        self.encoders = nn.ModuleDict(encs)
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
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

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


class ARMultimodalVLM(nn.Module):
    """Compute-matched Autoregressive Next-Token Prediction baseline (image/audio prefix -> causal text decoder)."""

    def __init__(self, modalities, dim=256, depth=4, heads=4, vocab=8192, ctx=32):
        super().__init__()
        self.modalities = list(modalities)
        self.encoders = nn.ModuleDict()
        if "V" in modalities:
            self.encoders["V"] = PatchViTEncoder(3, (128, 128), (16, 16), dim=dim, depth=depth, heads=heads, out_dim=dim)
        if "A" in modalities:
            self.encoders["A"] = PatchViTEncoder(1, (64, 128), (8, 16), dim=dim, depth=depth, heads=heads, out_dim=dim)
        # Causal Transformer Decoder also serves as T encoder for fair probing
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.zeros(1, ctx + 1, dim))
        nn.init.normal_(self.pos, std=0.01)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 4,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.dec = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab)
        self.t_head = nn.Linear(dim, dim)
        self.split_ratio = None
        self.d_sh = {m: dim for m in modalities}

    def encode(self, m, x):
        if m in self.encoders:
            return self.encoders[m](x)
        # Text representation via causal decoder hidden states (masked mean pool)
        B, L = x.shape
        pad = x == 0
        causal = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.tok(x) + self.pos[:, :L]
        h = self.norm(self.dec(h, mask=causal, src_key_padding_mask=pad))
        keep = (~pad).float().unsqueeze(-1)
        return self.t_head((h * keep).sum(1) / keep.sum(1).clamp(min=1.0))

    def split(self, m, h):
        return h, None

    def ar_loss(self, prefix_h: torch.Tensor, text_ids: torch.Tensor) -> torch.Tensor:
        # Prefix token [B, 1, D] + text_ids[:, :-1] -> predict text_ids[:, :]
        B, L = text_ids.shape
        inp = text_ids[:, :-1]
        tgt = text_ids[:, :]  # position 0 (prefix) predicts token 0 (<bos>), pos t predicts token t
        tok_e = self.tok(inp)
        seq = torch.cat([prefix_h.unsqueeze(1), tok_e], dim=1) + self.pos[:, :L]
        causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), diagonal=1)
        h = self.norm(self.dec(seq, mask=causal))
        logits = self.lm_head(h)
        # Predict tokens 1..L-1 (skip <bos> at 0, ignore <pad>=0)
        return F.cross_entropy(logits[:, 1:].reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=0)


# --------------------------------------------------------------------------- Dataset Bundle
class RealDatasetBundle:
    def __init__(self, device, data_frac=1.0, seed=0):
        self.device = device
        self.vocab = json.loads((PROC_DIR / "vocab.json").read_text())
        self.vocab_size = len(self.vocab["itos"])
        self.ctx = self.vocab["ctx"]

        f_tr = torch.load(PROC_DIR / "flickr8k_train.pt", weights_only=True)
        f_va = torch.load(PROC_DIR / "flickr8k_val.pt", weights_only=True)
        f_te = torch.load(PROC_DIR / "flickr8k_test.pt", weights_only=True)
        if data_frac < 1.0:
            g = torch.Generator().manual_seed(seed + 999)
            n_keep = max(256, int(len(f_tr["images"]) * data_frac))
            idx = torch.randperm(len(f_tr["images"]), generator=g)[:n_keep]
            self.vt_tr_img = f_tr["images"][idx]
            self.vt_tr_cap = f_tr["captions"][idx]
        else:
            self.vt_tr_img = f_tr["images"]
            self.vt_tr_cap = f_tr["captions"]
        self.vt_va_img, self.vt_va_cap = f_va["images"], f_va["captions"]
        self.vt_te_img, self.vt_te_cap = f_te["images"], f_te["captions"]

        esc = torch.load(PROC_DIR / "esc50.pt", weights_only=True)
        tr_m = esc["folds"] != 5
        te_m = esc["folds"] == 5
        esc_mels_tr, esc_caps_tr, esc_y_tr = esc["mels"][tr_m], esc["captions"][tr_m], esc["targets"][tr_m]
        if data_frac < 1.0:
            g = torch.Generator().manual_seed(seed + 1999)
            n_keep = max(256, int(len(esc_mels_tr) * data_frac))
            idx = torch.randperm(len(esc_mels_tr), generator=g)[:n_keep]
            esc_mels_tr, esc_caps_tr, esc_y_tr = esc_mels_tr[idx], esc_caps_tr[idx], esc_y_tr[idx]
        self.at_tr_mel, self.at_tr_cap, self.at_tr_y = esc_mels_tr, esc_caps_tr, esc_y_tr
        self.at_te_mel, self.at_te_cap, self.at_te_y = esc["mels"][te_m], esc["captions"][te_m], esc["targets"][te_m]

        self.stsb_tr = torch.load(PROC_DIR / "stsb_train.pt", weights_only=True)
        self.stsb_va = torch.load(PROC_DIR / "stsb_val.pt", weights_only=True)
        self.stsb_te = torch.load(PROC_DIR / "stsb_test.pt", weights_only=True)

        # CIFAR-100 if downloaded
        self.has_cifar = (DATA_DIR / "cifar100/cifar-100-python").is_dir()
        if self.has_cifar:
            c_tr = torchvision.datasets.CIFAR100(root=str(DATA_DIR / "cifar100"), train=True, download=False)
            c_te = torchvision.datasets.CIFAR100(root=str(DATA_DIR / "cifar100"), train=False, download=False)
            self.cif_tr_x = torch.from_numpy(c_tr.data).permute(0, 3, 1, 2).contiguous()  # uint8 (50k,3,32,32)
            self.cif_tr_y = torch.tensor(c_tr.targets, dtype=torch.long)
            self.cif_te_x = torch.from_numpy(c_te.data).permute(0, 3, 1, 2).contiguous()
            self.cif_te_y = torch.tensor(c_te.targets, dtype=torch.long)

    def sample_vt(self, bs: int):
        idx = torch.randint(0, len(self.vt_tr_img), (bs,))
        img = self.vt_tr_img[idx].to(self.device, non_blocking=True)
        c1_i = torch.randint(0, 5, (bs,))
        c2_i = (c1_i + torch.randint(1, 5, (bs,))) % 5
        c1 = self.vt_tr_cap[idx, c1_i].to(self.device, non_blocking=True).long()
        c2 = self.vt_tr_cap[idx, c2_i].to(self.device, non_blocking=True).long()
        return [aug_image_batch(img), aug_image_batch(img)], [aug_text_batch(c1), aug_text_batch(c2)]

    def sample_at(self, bs: int):
        idx = torch.randint(0, len(self.at_tr_mel), (bs,))
        mel = self.at_tr_mel[idx].to(self.device, non_blocking=True)
        c1_i = torch.randint(0, 5, (bs,))
        c2_i = (c1_i + torch.randint(1, 5, (bs,))) % 5
        c1 = self.at_tr_cap[idx, c1_i].to(self.device, non_blocking=True).long()
        c2 = self.at_tr_cap[idx, c2_i].to(self.device, non_blocking=True).long()
        return [aug_audio_batch(mel), aug_audio_batch(mel)], [aug_text_batch(c1), aug_text_batch(c2)]


# --------------------------------------------------------------------------- Training
def ordered_pairs(modalities):
    pairs = []
    if "V" in modalities and "T" in modalities:
        pairs += [("V", "T"), ("T", "V")]
    if "A" in modalities and "T" in modalities:
        pairs += [("A", "T"), ("T", "A")]
    return pairs



class FairBiSDLoss(nn.Module):
    """Coordinate-mean MSE + exact Epps-Pulley N*EP SIGReg (LeJEPA scaling) + float32 supply-demand readouts."""

    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg
        self.sigreg = SIGReg(num_slices=cfg.num_slices)

    def _ep(self, z):
        # Exact LeJEPA Epps-Pulley statistic scales with batch size N
        return z.shape[0] * self.sigreg(z.float())

    def _q(self, z):
        zf = z.detach().float()
        d_val = self.sigreg(zf)
        d_zero = self.sigreg.zero_value(*zf.shape, zf.device)
        return R.demand(zf, d_val, d_zero, self.cfg.gamma)

    def _k(self, h, z):
        return R.supply(h.float(), z.float(), self.cfg.gamma, self.cfg.rho)

    def forward(self, model, batch: dict):
        cfg = self.cfg
        method = cfg.method
        split = model.split_ratio is not None
        device = next(model.parameters()).device
        total = torch.zeros((), device=device, dtype=torch.float32)
        logs: dict[str, float] = {}
        pooled = []

        def add(name, val, w=1.0):
            nonlocal total
            total = total + w * val.float()
            logs[name] = logs.get(name, 0.0) + float(val.detach())

        for ptype, sub in batch.items():
            outs = {}
            for m, views in sub.items():
                vs = [model.project(m, model.encode(m, v)) for v in views]
                with torch.amp.autocast("cuda", enabled=False):
                    cal = calib if (cfg.calibrate and method == "bisd") else (lambda z: z.float())
                    zsh = [cal(o["z_sh"].float()) for o in vs]
                    zpr = [cal(o["z_pr"].float()) for o in vs] if split else None
                    outs[m] = {"o": vs[0], "zsh": zsh[0], "zpr": zpr[0] if split else None}
                    # Coordinate-mean MSE prediction (O(1) scale, matching LeJEPA paper)
                    c_sh = torch.stack(zsh).mean(0)
                    add(f"pred/{m}", torch.stack([(z - c_sh).pow(2).mean() for z in zsh]).mean())
                    if split:
                        c_pr = torch.stack(zpr).mean(0)
                        add(f"pred/{m}", torch.stack([(z - c_pr).pow(2).mean() for z in zpr]).mean())
                    if method in ("joint_sigreg", "joint_vicreg") or (method == "bisd" and cfg.pooled_demand):
                        pooled.append(zsh[0])
                        if split:
                            pooled.append(zpr[0])
                    elif method in ("bisd", "sadl_cross", "lejepa", "lejepa_sadl"):
                        n_mod = max(len(model.modalities), 1)
                        w = cfg.lambda_d / (n_mod if method == "bisd" else 1)
                        add(f"sigreg/{m}", self._ep(zsh[0]), w)
                        if split:
                            add(f"sigreg/{m}", self._ep(zpr[0]), w)
                    if method in ("bisd", "sadl_cross", "lejepa_sadl") and cfg.use_intra:
                        o = vs[0]
                        z_full = torch.cat([zsh[0], zpr[0]], 1) if split else zsh[0]
                        q = self._q(z_full)
                        k = self._k(o["h"], z_full)
                        add(f"s_intra/{m}", R.supply_hinge(q, k), cfg.lambda_s)
                    if method == "bisd" and split and cfg.use_decor:
                        add(f"decor/{m}", decorrelation(vs[0]["h_sh"].float(), vs[0]["h_pr"].float()), cfg.lambda_perp)

            if method in ("lejepa", "lejepa_sadl"):
                continue
            mods = list(sub)
            for a in mods:
                for b in mods:
                    if a == b or f"{a}->{b}" not in model.cross:
                        continue
                    pred = model.cross[f"{a}->{b}"](outs[a]["zsh"]).float()
                    with torch.amp.autocast("cuda", enabled=False):
                        add(f"cross/{a}->{b}", (pred - outs[b]["zsh"].float()).pow(2).mean(), 1.5)
                        if method != "bisd" or not cfg.use_cross_hinge:
                            continue
                        if cfg.hinge_directions and f"{a}->{b}" not in cfg.hinge_directions:
                            continue
                        q = self._q(outs[a]["zsh"])
                        h_t = outs[b]["o"]["h"] if cfg.cross_supply_full else outs[b]["o"]["h_sh"]
                        k = self._k(h_t, outs[b]["zsh"])
                        add(f"s_cross/{a}->{b}", R.supply_hinge(q, k), cfg.lambda_s)
                        logs[f"active/{a}->{b}"] = float(k.detach() < q)

        if pooled:
            with torch.amp.autocast("cuda", enabled=False):
                zp = torch.cat(pooled, 0)
                if method == "joint_vicreg":
                    add("vicreg/pooled", vicreg_terms(zp) * 0.05, 1.0)
                else:
                    add("sigreg/pooled", self._ep(zp), cfg.lambda_d)
        logs["total"] = float(total.detach())
        return total, logs

def clip_loss(z_a: torch.Tensor, z_b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    za = F.normalize(z_a.float(), dim=1)
    zb = F.normalize(z_b.float(), dim=1)
    s = logit_scale.exp().clamp(max=100.0)
    logits = s * (za @ zb.T)
    labels = torch.arange(len(za), device=za.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def train_one(bundle: RealDatasetBundle, method: str, modalities: list[str], *,
              steps=2000, batch_size=256, dim=256, depth=4, heads=4, seed=0,
              split_ratio=0.5, loss_overrides=None, lr=5e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = bundle.device
    pairs = ordered_pairs(modalities)

    if method == "ar_vlm":
        model = ARMultimodalVLM(modalities, dim=dim, depth=depth, heads=heads,
                                vocab=bundle.vocab_size, ctx=bundle.ctx).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        t0 = time.time()
        for step in range(steps):
            lr_now = lr * 0.5 * (1 + math.cos(math.pi * step / max(steps, 1)))
            for pg in opt.param_groups:
                pg["lr"] = max(lr_now, lr * 0.05)
            loss = torch.zeros((), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if "V" in modalities and "T" in modalities:
                    vs, ts = bundle.sample_vt(batch_size)
                    loss = loss + model.ar_loss(model.encode("V", vs[0]), ts[0])
                if "A" in modalities and "T" in modalities:
                    as_, ts = bundle.sample_at(batch_size)
                    loss = loss + model.ar_loss(model.encode("A", as_[0]), ts[0])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return model, {"train_sec": round(time.time() - t0, 2), "params": sum(p.numel() for p in model.parameters())}

    use_split = split_ratio if method == "bisd" else None
    model = RealMultimodalJEPA(modalities, dim=dim, depth=depth, heads=heads,
                               vocab=bundle.vocab_size, ctx=bundle.ctx,
                               proj_hidden=dim * 4, proj_dim=dim, split_ratio=use_split,
                               pred_hidden=dim * 2, pairs=pairs).to(device)

    ema_model = None
    if method == "vl_jepa_ema":
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    lcfg_kw = dict(lambda_d=0.05, lambda_s=0.05, lambda_perp=0.2, num_slices=128)
    if loss_overrides:
        lcfg_kw.update(loss_overrides)
    if method in ("bisd", "joint_sigreg", "joint_vicreg", "sadl_cross", "lejepa", "lejepa_sadl"):
        criterion = FairBiSDLoss(LossConfig(method=method, **lcfg_kw)).to(device)
    else:
        criterion = None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    t0 = time.time()
    hinge_active_counts = {}
    hinge_total_steps = 0

    for step in range(steps):
        # Warmup 5% + cosine decay
        if step < max(1, int(0.05 * steps)):
            lr_now = lr * (step + 1) / max(1, int(0.05 * steps))
        else:
            prog = (step - int(0.05 * steps)) / max(1, steps - int(0.05 * steps))
            lr_now = lr * 0.5 * (1 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = max(lr_now, lr * 0.02)

        batch = {}
        if "V" in modalities and "T" in modalities:
            vs, ts = bundle.sample_vt(batch_size)
            batch["VT"] = {"V": vs, "T": ts}
        elif "V" in modalities:
            vs, _ = bundle.sample_vt(batch_size)
            batch["V"] = {"V": vs}
        elif "T" in modalities and "A" not in modalities:
            _, ts = bundle.sample_vt(batch_size)
            batch["T"] = {"T": ts}

        if "A" in modalities and "T" in modalities:
            as_, ts = bundle.sample_at(batch_size)
            batch["AT"] = {"A": as_, "T": ts}
        elif "A" in modalities:
            as_, _ = bundle.sample_at(batch_size)
            batch["A"] = {"A": as_}

        opt.zero_grad(set_to_none=True)
        if method == "clip":
            loss = torch.zeros((), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ptype, sub in batch.items():
                    mods = list(sub)
                    outs = {m: model.project(m, model.encode(m, sub[m][0]))["z_sh"] for m in mods}
                    if len(mods) == 2:
                        loss = loss + clip_loss(outs[mods[0]], outs[mods[1]], model.logit_scale)
            loss.backward()
        elif method == "vl_jepa_ema":
            loss = torch.zeros((), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ptype, sub in batch.items():
                    mods = list(sub)
                    online_z = {m: model.project(m, model.encode(m, sub[m][0]))["z_sh"] for m in mods}
                    with torch.no_grad():
                        tgt_z = {m: ema_model.project(m, ema_model.encode(m, sub[m][1]))["z_sh"] for m in mods}
                    # Intra-modal EMA view prediction
                    for m in mods:
                        loss = loss + (F.normalize(online_z[m], dim=1) - F.normalize(tgt_z[m], dim=1)).pow(2).sum(1).mean()
                    # Cross-modal EMA prediction
                    for a in mods:
                        for b in mods:
                            if a != b and f"{a}->{b}" in model.cross:
                                pred = model.cross[f"{a}->{b}"](online_z[a])
                                loss = loss + (F.normalize(pred, dim=1) - F.normalize(tgt_z[b], dim=1)).pow(2).sum(1).mean()
            loss.backward()
        else:
            # Run encoders in bf16, supply/demand readouts automatically run in float32 inside readouts.py
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, logs = criterion(model, batch)
            loss.backward()
            hinge_total_steps += 1
            for k, v in logs.items():
                if k.startswith("active/"):
                    hinge_active_counts[k] = hinge_active_counts.get(k, 0.0) + v

        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if ema_model is not None:
            m_ema = 0.996
            with torch.no_grad():
                for p_o, p_t in zip(model.parameters(), ema_model.parameters()):
                    p_t.data.mul_(m_ema).add_(p_o.data, alpha=1.0 - m_ema)

    info = {
        "train_sec": round(time.time() - t0, 2),
        "params": sum(p.numel() for p in model.parameters()),
    }
    if hinge_total_steps > 0 and hinge_active_counts:
        info["hinge_active_rate"] = {k: round(v / hinge_total_steps, 4) for k, v in hinge_active_counts.items()}
    return model, info


# --------------------------------------------------------------------------- Evaluation
@torch.no_grad()
def extract_features(model, m: str, tensor: torch.Tensor, is_image=False, is_cifar=False, bs=256):
    model.eval()
    device = next(model.parameters()).device
    hs, zshs, hshs, hprs = [], [], [], []
    for i in range(0, len(tensor), bs):
        xb = tensor[i : i + bs].to(device)
        if is_cifar:
            xb = F.interpolate(xb.float() / 255.0, size=(128, 128), mode="bilinear", align_corners=False)
            mu = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            sd = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
            xb = (xb - mu) / sd
        elif is_image:
            xb = norm_image_batch(xb)
        elif m == "T":
            xb = xb.long()
        else:
            xb = xb.float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(m, xb)
            if hasattr(model, "project"):
                o = model.project(m, h)
                z_sh = o["z_sh"]
                h_sh, h_pr = o["h_sh"], o["h_pr"]
            else:
                z_sh, h_sh, h_pr = h, h, None
        hs.append(h.float().cpu())
        zshs.append(z_sh.float().cpu())
        hshs.append(h_sh.float().cpu())
        if h_pr is not None:
            hprs.append(h_pr.float().cpu())
    return {
        "h": torch.cat(hs, 0),
        "z_sh": torch.cat(zshs, 0),
        "h_sh": torch.cat(hshs, 0),
        "h_pr": torch.cat(hprs, 0) if hprs else None,
    }


def linear_probe_classify(h_tr: torch.Tensor, y_tr: torch.Tensor, h_te: torch.Tensor, y_te: torch.Tensor,
                          num_classes: int, device, epochs=60, bs=512) -> float:
    """Standard frozen-feature L2-regularized linear probe trained on GPU."""
    mu = h_tr.mean(0, keepdim=True)
    sd = h_tr.std(0, keepdim=True).clamp(min=1e-5)
    x_tr = ((h_tr - mu) / sd).to(device)
    x_te = ((h_te - mu) / sd).to(device)
    yt = y_tr.to(device)
    best_acc = 0.0
    # Hold out 10% of train for selecting weight decay (clean protocol)
    n_val = max(1, int(0.1 * len(x_tr)))
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(x_tr), generator=g)
    val_i, tr_i = perm[:n_val].to(device), perm[n_val:].to(device)
    best_wd, best_val = 1e-3, -1.0
    for wd in (1e-4, 1e-3, 1e-2):
        clf = nn.Linear(x_tr.shape[1], num_classes).to(device)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=wd)
        for ep in range(30):
            p = torch.randperm(len(tr_i), device=device)
            for s in range(0, len(tr_i), bs):
                idx = tr_i[p[s : s + bs]]
                loss = F.cross_entropy(clf(x_tr[idx]), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            va = (clf(x_tr[val_i]).argmax(1) == yt[val_i]).float().mean().item()
        if va > best_val:
            best_val, best_wd = va, wd
    # Refit on full train with selected wd
    clf = nn.Linear(x_tr.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=best_wd)
    for ep in range(epochs):
        lr_now = 1e-2 * 0.5 * (1 + math.cos(math.pi * ep / epochs))
        for pg in opt.param_groups:
            pg["lr"] = max(lr_now, 1e-4)
        p = torch.randperm(len(x_tr), device=device)
        for s in range(0, len(x_tr), bs):
            idx = p[s : s + bs]
            loss = F.cross_entropy(clf(x_tr[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = (clf(x_te).argmax(1) == y_te.to(device)).float().mean().item() * 100.0
    return round(acc, 2)


def eval_stsb(model, bundle: RealDatasetBundle) -> dict:
    tr1 = extract_features(model, "T", bundle.stsb_tr["s1"])["h"]
    tr2 = extract_features(model, "T", bundle.stsb_tr["s2"])["h"]
    va1 = extract_features(model, "T", bundle.stsb_va["s1"])["h"]
    va2 = extract_features(model, "T", bundle.stsb_va["s2"])["h"]
    te1 = extract_features(model, "T", bundle.stsb_te["s1"])["h"]
    te2 = extract_features(model, "T", bundle.stsb_te["s2"])["h"]
    # Zero-shot cosine similarity Spearman rho
    cos_te = F.cosine_similarity(te1, te2, dim=1).numpy()
    zs_rho = float(spearmanr(cos_te, bundle.stsb_te["score"].numpy()).statistic)
    if math.isnan(zs_rho):
        zs_rho = 0.0
    # Frozen ridge probe on [|h1-h2|, h1*h2]
    def feat(a, b):
        a = F.normalize(a, dim=1)
        b = F.normalize(b, dim=1)
        return torch.cat([(a - b).abs(), a * b], dim=1)
    X_tr, y_tr = feat(tr1, tr2), bundle.stsb_tr["score"].unsqueeze(1)
    X_va, y_va = feat(va1, va2), bundle.stsb_va["score"].numpy()
    X_te, y_te = feat(te1, te2), bundle.stsb_te["score"].numpy()
    mu, sd = X_tr.mean(0), X_tr.std(0).clamp(min=1e-5)
    X_tr = torch.cat([(X_tr - mu) / sd, torch.ones(len(X_tr), 1)], 1)
    X_va = torch.cat([(X_va - mu) / sd, torch.ones(len(X_va), 1)], 1)
    X_te = torch.cat([(X_te - mu) / sd, torch.ones(len(X_te), 1)], 1)
    best_lam, best_vr = 10.0, -2.0
    I = torch.eye(X_tr.shape[1])
    for lam in (0.1, 1.0, 10.0, 100.0, 1000.0):
        w = torch.linalg.solve(X_tr.T @ X_tr + lam * I, X_tr.T @ y_tr)
        p_va = (X_va @ w).squeeze(1).numpy()
        r = float(spearmanr(p_va, y_va).statistic)
        if not math.isnan(r) and r > best_vr:
            best_vr, best_lam = r, lam
    w = torch.linalg.solve(X_tr.T @ X_tr + best_lam * I, X_tr.T @ y_tr)
    p_te = (X_te @ w).squeeze(1).numpy()
    pr_rho = float(spearmanr(p_te, y_te).statistic)
    if math.isnan(pr_rho):
        pr_rho = 0.0
    return {"stsb_zs_rho": round(zs_rho * 100.0, 2), "stsb_probe_rho": round(pr_rho * 100.0, 2)}


@torch.no_grad()
def eval_flickr_retrieval(model, bundle: RealDatasetBundle, method: str) -> dict:
    """Standard Flickr8k Test retrieval: 1,000 images x 5,000 captions (I->T and T->I R@1/R@5/R@10)."""
    device = bundle.device
    v_out = extract_features(model, "V", bundle.vt_te_img, is_image=True)
    # 1000 * 5 captions
    caps_flat = bundle.vt_te_cap.reshape(-1, bundle.ctx)
    t_out = extract_features(model, "T", caps_flat)
    zv = v_out["z_sh"].to(device)
    zt = t_out["z_sh"].to(device)

    if method == "ar_vlm":
        # Fit a linear ridge alignment map on Flickr8k train frozen features for fair retrieval readout
        v_tr = extract_features(model, "V", bundle.vt_tr_img[:2000], is_image=True)["h"]
        t_tr = extract_features(model, "T", bundle.vt_tr_cap[:2000, 0])["h"]
        I = torch.eye(v_tr.shape[1])
        W = torch.linalg.solve(v_tr.T @ v_tr + 10.0 * I, v_tr.T @ t_tr).to(device)
        sim = F.normalize(zv @ W, dim=1) @ F.normalize(zt, dim=1).T
    elif method == "clip":
        sim = F.normalize(zv, dim=1) @ F.normalize(zt, dim=1).T
    else:
        # Bidirectional predictor cosine similarity in shared space
        sim = torch.zeros(len(zv), len(zt), device=device)
        cnt = 0
        zv_in = calib(zv) if method == "bisd" else zv
        zt_in = calib(zt) if method == "bisd" else zt
        if hasattr(model, "cross") and "V->T" in model.cross:
            pv = model.cross["V->T"](zv_in)
            sim = sim + F.normalize(pv, dim=1) @ F.normalize(zt_in, dim=1).T
            cnt += 1
        if hasattr(model, "cross") and "T->V" in model.cross:
            pt = model.cross["T->V"](zt_in)
            sim = sim + F.normalize(zv_in, dim=1) @ F.normalize(pt, dim=1).T
            cnt += 1
        if cnt == 0:
            sim = F.normalize(zv, dim=1) @ F.normalize(zt, dim=1).T
        else:
            sim = sim / cnt

    # Image -> Text (each image i has 5 positive captions 5i..5i+4)
    ranks_i2t = []
    for i in range(len(zv)):
        order = torch.argsort(sim[i], descending=True)
        pos_mask = (order >= 5 * i) & (order < 5 * i + 5)
        best_rank = int(torch.nonzero(pos_mask, as_tuple=False)[0].item())
        ranks_i2t.append(best_rank)
    ranks_i2t = np.array(ranks_i2t)
    # Text -> Image (caption j belongs to image j // 5)
    order_t2i = torch.argsort(sim.T, dim=1, descending=True)
    gt_img = (torch.arange(len(zt), device=device) // 5).unsqueeze(1)
    ranks_t2i = torch.nonzero(order_t2i == gt_img, as_tuple=False)[:, 1].cpu().numpy()

    # Platonic alignment on paired test set (1000 images vs caption_0)
    h_v = v_out["h"]
    h_t0 = t_out["h"][::5]
    cka_vt = M.linear_cka(h_v, h_t0)
    mknn_vt = M.mutual_knn(h_v, h_t0, k=10)
    return {
        "i2t_r1": round(float((ranks_i2t < 1).mean() * 100.0), 2),
        "i2t_r5": round(float((ranks_i2t < 5).mean() * 100.0), 2),
        "i2t_r10": round(float((ranks_i2t < 10).mean() * 100.0), 2),
        "t2i_r1": round(float((ranks_t2i < 1).mean() * 100.0), 2),
        "t2i_r5": round(float((ranks_t2i < 5).mean() * 100.0), 2),
        "t2i_r10": round(float((ranks_t2i < 10).mean() * 100.0), 2),
        "cka_VT": round(cka_vt, 4),
        "mknn_VT": round(mknn_vt, 4),
    }


def evaluate_all(model, bundle: RealDatasetBundle, method: str, modalities: list[str]) -> dict:
    res = {}
    # Geometry on test sets
    if "V" in modalities:
        vo = extract_features(model, "V", bundle.vt_te_img, is_image=True)
        res["fH_V"] = round(float(R.variation_fraction(vo["h"])), 4)
        res["collapsed_V"] = bool(res["fH_V"] < 0.05)
        res["rankme_V"] = round(M.rankme(vo["h"]), 2)
        res["rankme_sh_V"] = round(M.rankme(vo["h_sh"]), 2)
        if vo["h_pr"] is not None:
            res["orth_V"] = round(M.mean_principal_cos(vo["h_sh"], vo["h_pr"]), 4)
        if bundle.has_cifar:
            # Use 20k train subset + full 10k test for crisp, fast linear probe
            c_tr_h = extract_features(model, "V", bundle.cif_tr_x[:20000], is_cifar=True)["h"]
            c_te_h = extract_features(model, "V", bundle.cif_te_x, is_cifar=True)["h"]
            res["cifar100_top1"] = linear_probe_classify(c_tr_h, bundle.cif_tr_y[:20000], c_te_h, bundle.cif_te_y, 100, bundle.device)

    if "T" in modalities:
        to = extract_features(model, "T", bundle.vt_te_cap[:, 0])
        res["fH_T"] = round(float(R.variation_fraction(to["h"])), 4)
        res["collapsed_T"] = bool(res["fH_T"] < 0.05)
        res["rankme_T"] = round(M.rankme(to["h"]), 2)
        res["rankme_sh_T"] = round(M.rankme(to["h_sh"]), 2)
        if to["h_pr"] is not None:
            res["orth_T"] = round(M.mean_principal_cos(to["h_sh"], to["h_pr"]), 4)
        res.update(eval_stsb(model, bundle))

    if "A" in modalities:
        ao_tr = extract_features(model, "A", bundle.at_tr_mel)
        ao_te = extract_features(model, "A", bundle.at_te_mel)
        res["fH_A"] = round(float(R.variation_fraction(ao_te["h"])), 4)
        res["collapsed_A"] = bool(res["fH_A"] < 0.05)
        res["rankme_A"] = round(M.rankme(ao_te["h"]), 2)
        res["rankme_sh_A"] = round(M.rankme(ao_te["h_sh"]), 2)
        if ao_te["h_pr"] is not None:
            res["orth_A"] = round(M.mean_principal_cos(ao_te["h_sh"], ao_te["h_pr"]), 4)
        res["esc50_top1"] = linear_probe_classify(ao_tr["h"], bundle.at_tr_y, ao_te["h"], bundle.at_te_y, 50, bundle.device)

    if "V" in modalities and "T" in modalities:
        res.update(eval_flickr_retrieval(model, bundle, method))

    if "A" in modalities and "T" in modalities:
        ao = extract_features(model, "A", bundle.at_te_mel)
        to_a = extract_features(model, "T", bundle.at_te_cap[:, 0])
        res["cka_AT"] = round(M.linear_cka(ao["h"], to_a["h"]), 4)
        res["mknn_AT"] = round(M.mutual_knn(ao["h"], to_a["h"], k=10), 4)

    res["any_collapsed"] = any(res.get(f"collapsed_{m}", False) for m in modalities)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["sanity", "main", "ladder", "scaling", "ablation", "wm"])
    ap.add_argument("--out", default="/mnt/data/zimo/bisd_jepa_exp/runs/real_results")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / (f"{a.suite}_{a.tag}.json" if a.tag else f"{a.suite}.json")
    results = json.loads(out_file.read_text()) if out_file.exists() else {}

    def save():
        out_file.write_text(json.dumps(results, indent=2))

    if a.suite == "sanity":
        bundle = RealDatasetBundle(device)
        for meth in ["joint_sigreg", "sadl_cross", "vl_jepa_ema", "clip", "ar_vlm", "bisd"]:
            key = f"{meth}_s0"
            print(f"\n>>> [SANITY] {meth}", flush=True)
            model, info = train_one(bundle, meth, ["V", "T", "A"], steps=800, seed=0)
            ev = evaluate_all(model, bundle, meth, ["V", "T", "A"])
            results[key] = {**info, **ev}
            print(json.dumps({key: results[key]}), flush=True)
            save()

    elif a.suite == "main":
        bundle = RealDatasetBundle(device)
        # 3 seeds across all trimodal methods + unimodal references
        specs = [
            ("unimodal_lejepa_V", "lejepa", ["V"]),
            ("unimodal_lejepa_T", "lejepa", ["T"]),
            ("unimodal_lejepa_A", "lejepa", ["A"]),
            ("unimodal_sadl_V", "lejepa_sadl", ["V"]),
            ("unimodal_sadl_T", "lejepa_sadl", ["T"]),
            ("unimodal_sadl_A", "lejepa_sadl", ["A"]),
            ("joint_sigreg", "joint_sigreg", ["V", "T", "A"]),
            ("joint_vicreg", "joint_vicreg", ["V", "T", "A"]),
            ("sadl_cross", "sadl_cross", ["V", "T", "A"]),
            ("vl_jepa_ema", "vl_jepa_ema", ["V", "T", "A"]),
            ("clip", "clip", ["V", "T", "A"]),
            ("ar_vlm", "ar_vlm", ["V", "T", "A"]),
            ("bisd", "bisd", ["V", "T", "A"]),
        ]
        for label, meth, mods in specs:
            for seed in ([int(x) for x in a.seeds.split(",")] if a.seeds else [0, 1, 2]):
                key = f"{label}_s{seed}"
                if key in results:
                    continue
                print(f"\n>>> [MAIN] {key}", flush=True)
                model, info = train_one(bundle, meth, mods, steps=a.steps, seed=seed)
                ev = evaluate_all(model, bundle, meth, mods)
                results[key] = {**info, **ev}
                print(json.dumps({key: results[key]}), flush=True)
                save()

    elif a.suite == "ladder":
        bundle = RealDatasetBundle(device)
        for meth in ["joint_sigreg", "sadl_cross", "bisd"]:
            for mods in [["V", "T"], ["A", "T"]]:
                for seed in ([int(x) for x in a.seeds.split(",")] if a.seeds else [0, 1, 2]):
                    key = f"{meth}_{str().join(mods)}_s{seed}"
                    if key in results:
                        continue
                    print(f"\n>>> [LADDER] {key}", flush=True)
                    model, info = train_one(bundle, meth, mods, steps=a.steps, seed=seed)
                    ev = evaluate_all(model, bundle, meth, mods)
                    results[key] = {**info, **ev}
                    print(json.dumps({key: results[key]}), flush=True)
                    save()

    elif a.suite == "scaling":
        # 4 model sizes x 3 methods (bisd, joint_sigreg, clip, ar_vlm) + data scaling
        bundle_full = RealDatasetBundle(device)
        model_grid = [
            ("tiny", 128, 2, 4),
            ("small", 256, 4, 4),
            ("medium", 384, 6, 6),
            ("base", 512, 8, 8),
        ]
        for tag, dim, depth, heads in model_grid:
            for meth in ["joint_sigreg", "clip", "ar_vlm", "bisd"]:
                key = f"model_{tag}_{meth}_s0"
                if key in results:
                    continue
                print(f"\n>>> [SCALING-MODEL] {key}", flush=True)
                model, info = train_one(bundle_full, meth, ["V", "T", "A"], steps=a.steps,
                                        dim=dim, depth=depth, heads=heads, seed=0)
                ev = evaluate_all(model, bundle_full, meth, ["V", "T", "A"])
                results[key] = {**info, **ev, "scale_tag": tag, "dim": dim, "depth": depth}
                print(json.dumps({key: results[key]}), flush=True)
                save()
        # Data scaling (12.5%, 25%, 50%, 100%)
        for frac in (0.125, 0.25, 0.5, 1.0):
            b_sub = bundle_full if frac == 1.0 else RealDatasetBundle(device, data_frac=frac, seed=0)
            for meth in ["joint_sigreg", "clip", "ar_vlm", "bisd"]:
                key = f"data_{frac}_{meth}_s0"
                if key in results:
                    continue
                print(f"\n>>> [SCALING-DATA] {key}", flush=True)
                model, info = train_one(b_sub, meth, ["V", "T", "A"], steps=a.steps, seed=0)
                ev = evaluate_all(model, b_sub, meth, ["V", "T", "A"])
                results[key] = {**info, **ev, "data_frac": frac}
                print(json.dumps({key: results[key]}), flush=True)
                save()

    elif a.suite == "ablation":
        bundle = RealDatasetBundle(device)
        ablations = [
            ("full_bisd", 0.5, {}),
            ("no_intra", 0.5, {"use_intra": False}),
            ("no_cross_hinge", 0.5, {"use_cross_hinge": False}),
            ("oneway_T_to_A_only", 0.5, {"hinge_directions": ["T->A"]}),
            ("cross_supply_full", 0.5, {"cross_supply_full": True}),
            ("no_split", None, {}),
            ("no_decor", 0.5, {"use_decor": False}),
            ("no_calibrate", 0.5, {"calibrate": False}),
            ("pooled_demand", 0.5, {"pooled_demand": True}),
            ("lam_s_1e-4", 0.5, {"lambda_s": 1e-4}),
            ("lam_s_1e-3", 0.5, {"lambda_s": 1e-3}),
            ("lam_s_1e-1", 0.5, {"lambda_s": 1e-1}),
            ("lam_s_1.0", 0.5, {"lambda_s": 1.0}),
            ("rho_0.25", 0.25, {}),
            ("rho_0.75", 0.75, {}),
        ]
        for tag, sr, ov in ablations:
            for seed in (0, 1):
                key = f"{tag}_s{seed}"
                if key in results:
                    continue
                print(f"\n>>> [ABLATION] {key}", flush=True)
                model, info = train_one(bundle, "bisd", ["V", "T", "A"], steps=a.steps,
                                        seed=seed, split_ratio=sr, loss_overrides=ov)
                ev = evaluate_all(model, bundle, "bisd", ["V", "T", "A"])
                results[key] = {**info, **ev}
                print(json.dumps({key: results[key]}), flush=True)
                save()

    elif a.suite == "wm":
        from train_wm import plan_success, train_wm
        for meth in ["lewm", "lewm_sadl", "joint_sigreg", "bisd"]:
            for seed in range(5):
                key = f"wm_{meth}_s{seed}"
                if key in results:
                    continue
                print(f"\n>>> [WM] {key}", flush=True)
                wm, env = train_wm(meth, steps=600, seed=seed, log_every=300)
                sr = plan_success(wm, env, episodes=50, iters=30)
                results[key] = {"method": meth, "seed": seed, "success_rate": round(sr * 100.0, 2)}
                print(json.dumps({key: results[key]}), flush=True)
                save()

    print(f"=== SUITE {a.suite} COMPLETE -> {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
