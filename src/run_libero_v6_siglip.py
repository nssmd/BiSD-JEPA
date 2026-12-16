"""LIBERO-40 v6 (Plan A, zero-hardcode): frozen SigLIP text features + 5 apples-to-apples modes.

All 5 modes share: frozen `google/siglip-base-patch16-224` text features (precomputed bank), two
SmallViTs (agent-view + wrist), proprio MLP, identical 4/1/1 per-task episode split, 3000 steps,
bs=64, AdamW + cosine LR, identical per-modality latent shapes (z_full = 576, z_sh_state = 288).

  visual_only         language ignored (z_L = 0); lower bound.
  static_align        frame-to-text alignment static_l2s(z_L) vs z_sh_t (+40-way frame-text InfoNCE);
                      intent = static_l2s(z_L) - z_sh_t. No split, no history.
  tangent_memoryless  low-rank bilinear tangent head dz = J(z_sh) g(z_L) + drift(z_sh, z_L) trained with
                      cos + CKA + MSE + 40-way same-state tangent InfoNCE. No split, no history.
  lang_bc             capacity-matched language-conditioned BC: same ViTs + SigLIP adapter + hist_gru +
                      progress head + token PhaseAttn + same intent head + odd actor_xyz/actor_wg;
                      trained ONLY by the action loss (no tangent supervision, no split).
  bisd_v6 (ours)      BiSD shared/private split (decorrelation, CalibLayer, per-block SIGReg on V/W/P;
                      L gets decorrelation + CalibLayer only (no isotropic-Gaussian SIGReg on 40 prompts)),
                      bidirectional cross-modal supply hinges on the shared block, proprio-anchored hist_gru,
                      self-supervised progress head, token-level gated PhaseAttn over SigLIP tokens,
                      bilinear tangent head (k=16) + 40-way tangent InfoNCE (w=0.3), 10% null-prompt dropout.

The model never sees any hand-written lexical feature: language enters ONLY through frozen SigLIP
features. Hand-written probe strings live exclusively in the EVAL-ONLY block at the end of this file
and are read only by `eval_offline()` / the bank builder (never by the model or by `train()`).

`transformers` is imported lazily within `FrozenSigLIPText.__init__` so that the MuJoCo evaluator can
import `BiSDTangentJEPAv6` in an environment without `transformers`.

Usage:
  python3 run_libero_v6_siglip.py --build-bank-only            # once, before parallel training
  python3 run_libero_v6_siglip.py --mode bisd_v6 --seeds 0
"""
from __future__ import annotations

import argparse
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bisd import metrics as M
from bisd import readouts as R
from bisd.losses import decorrelation
from bisd.models import Block, Projector
from bisd.sigreg import SIGReg

# ----------------------------------------------------------------------------- paths / constants
DATA_CACHE = Path("/mnt/data/zimo/bisd_jepa_exp/data/processed/libero_240_96.pt")
CKPT_DIR = Path("/mnt/data/zimo/bisd_jepa_exp/runs/libero_ckpts_v6")
OUT_DIR = Path("/mnt/data/zimo/bisd_jepa_exp/runs/real_results/libero_v6")
BANK_PATH = CKPT_DIR / "siglip_text_bank.pt"
BANK_META_PATH = CKPT_DIR / "siglip_text_bank.meta.json"

SIGLIP_NAME = "google/siglip-base-patch16-224"
SIGLIP_MAX_LEN = 64
SIGLIP_DIM = 768
SIGLIP_TEXT_PARAMS_EXPECTED = 110_271_744

MODES = ("visual_only", "static_align", "tangent_memoryless", "lang_bc", "bisd_v6")
NULL_PROMPT = ""
TAU = 4            # dataset frames between z_t and z_{t+tau} (cache splits were built with tau=4)
HIST_LEN = 6       # causal history length
HIST_STRIDE = 2    # dataset-frame stride == replan stride at deployment (5 env steps per dataset frame)
NCE_TEMP = 0.1


def norm_prompt(s: str) -> str:
    """Canonical bank key: lower-case, underscores -> spaces, collapsed whitespace."""
    return " ".join(str(s).replace("_", " ").lower().split())


# ----------------------------------------------------------------------------- frozen SigLIP text bank
class FrozenSigLIPText:
    """Frozen SigLIP text tower. `transformers` is imported HERE only (lazy)."""

    def __init__(self, name: str = SIGLIP_NAME, device="cuda", max_len: int = SIGLIP_MAX_LEN):
        from transformers import AutoTokenizer, SiglipTextModel  # lazy import (eval env lacks transformers)
        self.name, self.max_len, self.device = name, max_len, torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = SiglipTextModel.from_pretrained(name).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))

    @torch.no_grad()
    def encode(self, texts: list[str], bs: int = 64) -> dict:
        out = {}
        for i in range(0, len(texts), bs):
            chunk = list(texts[i:i + bs])
            # SigLIP was trained with max_length padding and no attention mask -> feed input_ids only.
            enc = self.tokenizer(chunk, padding="max_length", max_length=self.max_len, truncation=True,
                                 return_tensors="pt")
            o = self.model(input_ids=enc["input_ids"].to(self.device))
            raw = self.tokenizer(chunk, padding=False, truncation=True, max_length=self.max_len)["input_ids"]
            for j, t in enumerate(chunk):
                n_valid = max(1, min(len(raw[j]), self.max_len))  # real tokens incl. EOS ("" -> 1 token)
                valid = torch.zeros(self.max_len, dtype=torch.bool)
                valid[:n_valid] = True
                out[t] = {
                    "seq": o.last_hidden_state[j].detach().float().cpu().to(torch.float16).clone(),
                    "pool": o.pooler_output[j].detach().float().cpu().to(torch.float16).clone(),
                    "valid": valid,
                }
        return out


def load_bank(path: Path = BANK_PATH) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True) if Path(path).exists() else {}


def frozen_siglip_params() -> int:
    if BANK_META_PATH.exists():
        try:
            return int(json.loads(BANK_META_PATH.read_text())["params_frozen_siglip"])
        except Exception:
            pass
    return SIGLIP_TEXT_PARAMS_EXPECTED


def ensure_bank(prompts: list[str], path: Path = BANK_PATH, device="cuda", allow_build=True) -> dict:
    """Load the bank; encode any missing prompts with frozen SigLIP and save atomically."""
    keys = list(dict.fromkeys(norm_prompt(p) for p in prompts))
    bank = load_bank(path)
    missing = [k for k in keys if k not in bank]
    if missing:
        if not allow_build:
            raise KeyError(f"{len(missing)} prompts missing from {path}: {missing[:5]} ...")
        print(f"[bank] encoding {len(missing)} new prompts with frozen {SIGLIP_NAME} ...", flush=True)
        enc = FrozenSigLIPText(device=device)
        bank.update(enc.encode(missing))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + f".tmp{os.getpid()}")
        torch.save(bank, tmp)
        os.replace(tmp, path)
        meta = {"siglip_name": SIGLIP_NAME, "max_len": SIGLIP_MAX_LEN, "dim": SIGLIP_DIM,
                "params_frozen_siglip": enc.n_params, "n_prompts": len(bank),
                "key_format": "norm_prompt(): lower-case, '_'->' ', collapsed whitespace",
                "entry_format": {"seq": "(64,768) float16", "pool": "(768,) float16", "valid": "(64,) bool"}}
        BANK_META_PATH.write_text(json.dumps(meta, indent=2))
        print(f"[bank] saved {len(bank)} prompts -> {path} (SigLIP text params={enc.n_params})", flush=True)
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return bank


def bank_lang_table(bank: dict, prompts: list[str], device="cpu"):
    """Stack bank entries for `prompts` -> (seq (J,64,768) f32, pool (J,768) f32, valid (J,64) bool)."""
    keys = [norm_prompt(p) for p in prompts]
    miss = [k for k in keys if k not in bank]
    if miss:
        raise KeyError(f"prompts missing from SigLIP bank (rebuild with --build-bank-only "
                       f"--extra-prompts-file ...): {miss}")
    seq = torch.stack([bank[k]["seq"] for k in keys], 0).float().to(device)
    pool = torch.stack([bank[k]["pool"] for k in keys], 0).float().to(device)
    valid = torch.stack([bank[k]["valid"] for k in keys], 0).bool().to(device)
    return seq, pool, valid


# ----------------------------------------------------------------------------- data (pol/tok ignored)
class LiberoCleanBundle:
    """Loads libero_240_96.pt directly. Keeps ONLY images, proprio, actions, prompt string, task id
    (and the cached long-horizon flag, used exclusively as an eval-subset label). Cached `tok`/`pol`
    fields are dropped and never touched."""

    def __init__(self, cache: Path = DATA_CACHE, tau=TAU, hist_len=HIST_LEN, hist_stride=HIST_STRIDE):
        self.tau, self.hist_len, self.hist_stride = tau, hist_len, hist_stride
        c = torch.load(cache, map_location="cpu", weights_only=False)
        self.splits = c["splits"]
        self.state_mu = c["state_mu"].float()
        self.state_sd = c["state_sd"].float().clamp(min=1e-4)
        self.ep_data = []
        for ep in c["ep_data"]:
            self.ep_data.append({
                "img": ep["img"], "wimg": ep["wimg"], "state": ep["state"].float(),
                "actions": ep["actions"].float(), "prompt": norm_prompt(ep["prompt"]),
                "task_id": int(ep["task_id"]), "long_h": bool(ep.get("long_h", False)),
            })
        del c
        n_tasks = max(e["task_id"] for e in self.ep_data) + 1
        prompts = [None] * n_tasks
        for e in self.ep_data:
            if prompts[e["task_id"]] is None:
                prompts[e["task_id"]] = e["prompt"]
            assert prompts[e["task_id"]] == e["prompt"], "task_id <-> prompt mismatch in cache"
        assert all(p is not None for p in prompts) and len(set(prompts)) == n_tasks
        self.task_prompts: list[str] = prompts
        for sp, pairs in self.splits.items():
            for ei, t in pairs:
                assert t + tau < len(self.ep_data[ei]["state"]), f"split {sp} incompatible with tau={tau}"
        print(f"LIBERO clean bundle: tasks={n_tasks} train={len(self.splits['train'])} "
              f"val={len(self.splits['val'])} test={len(self.splits['test'])}", flush=True)

    def to_gpu_cache(self, device):
        if getattr(self, "_gpu_ready", False):
            return
        offsets, cur = [], 0
        imgs, wimgs, sts, acts, tids, progs, longs = [], [], [], [], [], [], []
        for ep in self.ep_data:
            T = len(ep["state"])
            offsets.append(cur)
            cur += T
            imgs.append(ep["img"]); wimgs.append(ep["wimg"]); sts.append(ep["state"]); acts.append(ep["actions"])
            tids.append(torch.full((T,), ep["task_id"], dtype=torch.long))
            progs.append(torch.linspace(0.0, 1.0, T))
            longs.append(torch.full((T,), ep["long_h"], dtype=torch.bool))
        self.g_img = torch.cat(imgs, 0).to(device)
        self.g_wimg = torch.cat(wimgs, 0).to(device)
        self.g_st = (torch.cat(sts, 0).to(device) - self.state_mu.to(device)) / self.state_sd.to(device)
        self.g_act = torch.cat(acts, 0).to(device)
        self.g_tid = torch.cat(tids, 0).to(device)
        self.g_prog = torch.cat(progs, 0).to(device)
        self.g_long = torch.cat(longs, 0).to(device)
        self.g_splits, self.g_hist_idx = {}, {}
        K, S = self.hist_len, self.hist_stride
        for sp, pairs in self.splits.items():
            self.g_splits[sp] = torch.tensor([offsets[ei] + t for ei, t in pairs], dtype=torch.long, device=device)
            self.g_hist_idx[sp] = torch.tensor(
                [[offsets[ei] + max(0, t - (K - 1 - k) * S) for k in range(K)] for ei, t in pairs],
                dtype=torch.long, device=device)
        self._gpu_ready = True
        print(f"GPU-resident LIBERO cache: {self.g_img.shape[0]} frames on {device}", flush=True)

    def sample_batch(self, split: str, bs: int, device, indices=None, need_hist=True):
        self.to_gpu_cache(device)
        tbl = self.g_splits[split]
        sel = (torch.randint(0, len(tbl), (bs,), device=device) if indices is None
               else torch.as_tensor(indices, dtype=torch.long, device=device))
        ti = tbl[sel]
        tf = ti + self.tau
        out = {
            "img_t": self.g_img[ti], "wimg_t": self.g_wimg[ti], "st_t": self.g_st[ti],
            "img_f": self.g_img[tf], "wimg_f": self.g_wimg[tf], "st_f": self.g_st[tf],
            "act": self.g_act[ti], "task_id": self.g_tid[ti], "prog": self.g_prog[ti], "long_h": self.g_long[ti],
            "img_hist": None, "st_hist": None,
        }
        if need_hist:
            hi = self.g_hist_idx[split][sel]
            out["img_hist"], out["st_hist"] = self.g_img[hi], self.g_st[hi]
        return out


# ----------------------------------------------------------------------------- building blocks
def norm_img(x_u8: torch.Tensor, aug=False) -> torch.Tensor:
    x = x_u8.float() / 255.0
    if aug:
        B = x.shape[0]
        br = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
        x = (x * br).clamp(0.0, 1.0)
        dx = torch.randint(-4, 5, (1,)).item()
        dy = torch.randint(-4, 5, (1,)).item()
        x = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
    mu = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x - mu) / sd


class SmallViT(nn.Module):
    """Lightweight ViT for 96x96 frames (patch=12 -> 64 tokens); identical to the v4/v5 encoder."""

    def __init__(self, dim=192, depth=4, heads=4):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 12, 12)
        self.pos = nn.Parameter(torch.zeros(1, 64, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, dim)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x).mean(1))


class CalibLayer(nn.Module):
    """Z / sqrt(e_Z) with a running-EMA RMS buffer for exact batch-size-1 deployment."""

    def __init__(self, momentum: float = 0.05):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("running_rms", torch.tensor(1.0))

    def forward(self, z):
        if self.training and z.shape[0] > 1:
            rms = R.energy(z).sqrt()
            with torch.no_grad():
                self.running_rms.mul_(1.0 - self.momentum).add_(self.momentum * rms.detach())
            return z / rms
        return z / self.running_rms.clamp(min=1e-4)


def linear_cka_loss(x, y):
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    hsic = (x.T @ y).pow(2).sum()
    denom = ((x.T @ x).pow(2).sum() * (y.T @ y).pow(2).sum()).sqrt().clamp(min=1e-6)
    return 1.0 - hsic / denom


class SigLIPAdapter(nn.Module):
    """Trainable adapter over frozen SigLIP features: pooled summary + per-token projection."""

    def __init__(self, in_dim=SIGLIP_DIM, dim=192):
        super().__init__()
        self.pool_mlp = nn.Sequential(nn.LayerNorm(2 * in_dim), nn.Linear(2 * in_dim, 2 * dim), nn.GELU(),
                                      nn.Linear(2 * dim, dim))
        self.tok_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))

    def forward(self, seq, pool, valid):
        m = valid.to(seq.dtype).unsqueeze(-1)
        mean_tok = (seq * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.pool_mlp(torch.cat([pool, mean_tok], -1)), self.tok_proj(seq)


class BilinearTangentHead(nn.Module):
    """Lexicon-free low-rank bilinear head: dz = J(z_s) g(z_l) + drift(z_s, z_l), rank k.

    z_s: (B, S). z_l: (B, L) -> (B, S), or (B|1, J, L) candidate set -> (B, J, S).
    """

    def __init__(self, s_dim=288, l_dim=96, k=16, hidden=256):
        super().__init__()
        self.s_dim, self.k = s_dim, k
        self.J = nn.Sequential(nn.Linear(s_dim, hidden), nn.GELU(), nn.Linear(hidden, s_dim * k))
        self.g = nn.Sequential(nn.Linear(l_dim, 128), nn.GELU(), nn.Linear(128, k))
        self.drift = nn.Sequential(nn.Linear(s_dim + l_dim, 384), nn.GELU(), nn.Linear(384, s_dim))

    def forward(self, z_s, z_l):
        B = z_s.shape[0]
        Jm = self.J(z_s).view(B, self.s_dim, self.k)
        if z_l.dim() == 2:
            return torch.einsum("bsk,bk->bs", Jm, self.g(z_l)) + self.drift(torch.cat([z_s, z_l], -1))
        n = z_l.shape[1]
        z_l = z_l.expand(B, n, -1)
        lin = torch.einsum("bsk,bjk->bjs", Jm, self.g(z_l))
        return lin + self.drift(torch.cat([z_s.unsqueeze(1).expand(B, n, -1), z_l], -1))


def pick(x, idx):
    """x: (B'|1, J, D) -> (B, D) selecting candidate idx[b] for each sample b."""
    if x.shape[0] == 1:
        return x[0][idx]
    return x[torch.arange(idx.shape[0], device=idx.device), idx]


# ----------------------------------------------------------------------------- model
class BiSDTangentJEPAv6(nn.Module):
    def __init__(self, mode: str, dim=192, zdim=192, k_rank=16, siglip_dim=SIGLIP_DIM):
        super().__init__()
        assert mode in MODES, mode
        self.mode, self.dim = mode, dim
        self.split = mode == "bisd_v6"
        self.use_lang = mode != "visual_only"
        self.use_history = mode in ("lang_bc", "bisd_v6")
        self.has_tangent = mode in ("tangent_memoryless", "bisd_v6")
        self.has_intent_head = mode in ("tangent_memoryless", "lang_bc", "bisd_v6")
        self.odd_actor = mode != "visual_only"  # odd symmetry needs a nonzero intent

        self.d_sh = dim // 2
        self.zh = zdim // 2                   # 96 per block
        self.sh_state_dim = self.zh * 3        # 288
        self.full_state_dim = zdim * 3         # 576
        self.lang_dim = self.zh                # 96

        self.enc_v = SmallViT(dim=dim, depth=4, heads=4)
        self.enc_w = SmallViT(dim=dim, depth=4, heads=4)
        self.enc_p = nn.Sequential(nn.Linear(8, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        if self.use_lang:
            self.lang_adapter = SigLIPAdapter(siglip_dim, dim)

        mods = ("V", "W", "P") + (("L",) if self.use_lang else ())
        self.proj = nn.ModuleDict()
        self.cal = nn.ModuleDict()
        for m in mods:
            if self.split:
                self.proj[m + "_sh"] = Projector(self.d_sh, dim * 2, self.zh)
                self.proj[m + "_pr"] = Projector(dim - self.d_sh, dim * 2, self.zh)
                self.cal[m + "_sh"], self.cal[m + "_pr"] = CalibLayer(), CalibLayer()
            else:
                self.proj[m] = Projector(dim, dim * 2, zdim)  # unsplit: one projector, halves are not separated

        self.fwd_dyn = nn.Sequential(
            nn.Linear(self.full_state_dim + 70, 384), nn.GELU(),
            nn.Linear(384, 384), nn.GELU(),
            nn.Linear(384, self.full_state_dim),
        )

        if self.use_history:
            self.hist_v_proj = nn.Linear(dim, 32)
            self.hist_gru = nn.GRU(input_size=32 + 8, hidden_size=96, num_layers=1, batch_first=True)
            self.prog_head = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 1))
            self.phase_q = nn.Linear(96, dim)
            self.phase_k = nn.Linear(dim, dim)
            self.phase_v = nn.Linear(dim, dim)
            self.phase_gate = nn.Parameter(torch.tensor(0.20))

        if self.has_intent_head:
            self.intent_head = BilinearTangentHead(self.sh_state_dim, self.lang_dim, k=k_rank)
        if mode == "static_align":
            self.static_l2s = nn.Sequential(nn.Linear(self.lang_dim, 256), nn.GELU(), nn.Linear(256, self.sh_state_dim))

        self.actor_xyz = nn.Sequential(
            nn.Linear(self.full_state_dim + self.sh_state_dim, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 30))
        self.actor_wg = nn.Sequential(
            nn.Linear(self.full_state_dim + self.sh_state_dim + 1, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 40))

    # ---------------------------------------------------------------- encoders
    def encode_history(self, img_hist, st_hist, aug=False):
        if not self.use_history or img_hist is None:
            return None, None
        B, K, C, H, W = img_hist.shape
        st_in = (st_hist + 0.03 * torch.randn_like(st_hist)) if aug else st_hist
        with torch.no_grad():  # no visual shortcut through history; proprio anchors the GRU
            flat_v = self.enc_v(norm_img(img_hist.reshape(B * K, C, H, W), aug=aug)).reshape(B, K, self.dim)
        out, _ = self.hist_gru(torch.cat([self.hist_v_proj(flat_v.detach()), st_in], -1))
        h_last = out[:, -1, :]
        return h_last, torch.sigmoid(self.prog_head(h_last))

    def _project(self, m, h):
        if self.split:
            d = self.d_sh
            h_sh, h_pr = h[:, :d], h[:, d:]
            z_sh = self.cal[m + "_sh"](self.proj[m + "_sh"](h_sh))
            z_pr = self.cal[m + "_pr"](self.proj[m + "_pr"](h_pr))
            return h_sh, h_pr, z_sh, z_pr, torch.cat([z_sh, z_pr], 1)
        z = self.proj[m](h)
        return h, None, z[:, :self.zh], z[:, self.zh:], z

    def encode_state(self, img, wimg, st, aug=False):
        st_in = (st + 0.02 * torch.randn_like(st)) if aug else st
        h = {"V": self.enc_v(norm_img(img, aug=aug)), "W": self.enc_w(norm_img(wimg, aug=aug)), "P": self.enc_p(st_in)}
        o = {"h": h, "h_sh": {}, "h_pr": {}, "z_sh": {}, "z_pr": {}, "z": {}}
        for m in ("V", "W", "P"):
            o["h_sh"][m], o["h_pr"][m], o["z_sh"][m], o["z_pr"][m], o["z"][m] = self._project(m, h[m])
        o["z_sh_state"] = torch.cat([o["z_sh"][m] for m in ("V", "W", "P")], 1)
        o["z_full"] = torch.cat([o["z_sh_state"]] + [o["z_pr"][m] for m in ("V", "W", "P")], 1)
        return o

    def encode_lang(self, seq, pool, valid, h_hist=None):
        """Candidate table (J prompts) -> dict of tensors with leading dims (B|1, J)."""
        if not self.use_lang:
            return None
        hl_pool, tok = self.lang_adapter(seq, pool, valid)            # (J, D), (J, T, D)
        if self.use_history and h_hist is not None:
            q = self.phase_q(h_hist)                                 # (B, D)
            k, v = self.phase_k(tok), self.phase_v(tok)              # (J, T, D)
            sc = torch.einsum("bd,jtd->bjt", q, k) / math.sqrt(self.dim)
            sc = sc.masked_fill(~valid.unsqueeze(0), -1e4)
            av = torch.einsum("bjt,jtd->bjd", sc.softmax(-1).to(v.dtype), v)
            hl = hl_pool.unsqueeze(0) + torch.tanh(self.phase_gate).clamp(-0.45, 0.45) * av
        else:
            hl = hl_pool.unsqueeze(0)
        lead = hl.shape[:2]
        h_sh, h_pr, z_sh, z_pr, _ = self._project("L", hl.reshape(-1, hl.shape[-1]))
        rs = lambda t: None if t is None else t.reshape(*lead, t.shape[-1])
        return {"h": hl, "h_sh": rs(h_sh), "h_pr": rs(h_pr), "z_sh": rs(z_sh), "z_pr": rs(z_pr)}

    # ---------------------------------------------------------------- heads
    def predict_intent(self, z_sh_state, z_lang):
        """z_sh_state (B,288); z_lang (B,96) or (B|1,J,96) or None -> intent (B,288) / (B,J,288)."""
        if not self.use_lang or z_lang is None:
            return torch.zeros_like(z_sh_state)
        if self.mode == "static_align":
            s = self.static_l2s(z_lang)
            return s - (z_sh_state if z_lang.dim() == 2 else z_sh_state.unsqueeze(1))
        return self.intent_head(z_sh_state.detach(), z_lang)

    predict_tangent = predict_intent

    def predict_actions(self, z_full, intent, prog=None):
        """z_full (B,576), intent (B,288) or (B,J,288), prog (B,1) or None -> (B,[J,]10,7)."""
        B = z_full.shape[0]
        if prog is None:
            prog = torch.full((B, 1), 0.5, device=z_full.device, dtype=z_full.dtype)
        prog = prog.to(z_full.dtype)
        if intent.dim() == 3:
            n = intent.shape[1]
            z_full = z_full.unsqueeze(1).expand(B, n, -1)
            prog = prog.unsqueeze(1).expand(B, n, -1)
        lead = intent.shape[:-1]
        if self.odd_actor:
            xyz = 0.5 * (self.actor_xyz(torch.cat([z_full, intent], -1)) - self.actor_xyz(torch.cat([z_full, -intent], -1)))
        else:
            xyz = self.actor_xyz(torch.cat([z_full, intent], -1))
        wg = self.actor_wg(torch.cat([z_full, intent, prog], -1))
        return torch.cat([xyz.view(*lead, 10, 3), wg.view(*lead, 10, 4)], -1)

    @torch.no_grad()
    def policy_step(self, img, wimg, st, img_hist, st_hist, lang_tab, lang_idx):
        """Deployment path (identical to offline eval). lang_tab = (seq, pool, valid) of J prompts."""
        hh, pp = self.encode_history(img_hist, st_hist) if self.use_history else (None, None)
        s = self.encode_state(img, wimg, st)
        zl = pick(self.encode_lang(*lang_tab, h_hist=hh)["z_sh"], lang_idx) if self.use_lang else None
        return self.predict_actions(s["z_full"], self.predict_intent(s["z_sh_state"], zl), pp)


# ----------------------------------------------------------------------------- training
def train(bundle: LiberoCleanBundle, bank: dict, mode: str, steps=3000, bs=64, seed=0, lr=4e-4,
          null_drop=None, device=torch.device("cuda"), log_every=250):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    model = BiSDTangentJEPAv6(mode).to(device)
    sigreg = SIGReg(num_slices=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    n_tasks = len(bundle.task_prompts)
    null_idx = n_tasks
    LT = bank_lang_table(bank, bundle.task_prompts + [NULL_PROMPT], device)  # rows: tasks..., null
    p_null = ((0.10 if mode == "bisd_v6" else 0.0) if null_drop is None else float(null_drop)) if model.use_lang else 0.0

    def ep_reg(z): return z.shape[0] * sigreg(z.float())
    def q_read(z):
        zf = z.detach().float()
        return R.demand(zf, sigreg(zf), sigreg.zero_value(*zf.shape, zf.device), 1.0)
    def k_read(h, z): return R.supply(h.float(), z.float(), 1.0, 0.1)

    t0 = time.time()
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = max(lr * 0.5 * (1 + math.cos(math.pi * step / max(steps, 1))), 1.5e-5)
        b = bundle.sample_batch("train", bs, device, need_hist=model.use_history)
        tid = b["task_id"]
        lang_idx = tid
        if p_null > 0:
            lang_idx = torch.where(torch.rand(bs, device=device) < p_null, torch.full_like(tid, null_idx), tid)
        real = lang_idx != null_idx

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_hist = prog_pred = h_in = None
            if model.use_history:
                h_hist, prog_pred = model.encode_history(b["img_hist"], b["st_hist"], aug=True)
                h_in = None if torch.rand(1).item() < 0.30 else h_hist
            s_t = model.encode_state(b["img_t"], b["wimg_t"], b["st_t"], aug=True)
            s_f = model.encode_state(b["img_f"], b["wimg_f"], b["st_f"], aug=True)
            lang = model.encode_lang(*LT, h_hist=h_in)  # (B|1, n_tasks+1, .) or None

        with torch.amp.autocast("cuda", enabled=False):
            zfull_t, zfull_f = s_t["z_full"].float(), s_f["z_full"].float()
            zsh_t, zsh_f = s_t["z_sh_state"].float(), s_f["z_sh_state"].float()
            act_gt = b["act"].float()

            # 1) latent forward dynamics (+ self-supervised progress for history modes)
            pred_f = zfull_t + model.fwd_dyn(torch.cat([zfull_t, act_gt.reshape(bs, 70)], 1)).float()
            loss = (pred_f - zfull_f).pow(2).mean()
            if prog_pred is not None:
                loss = loss + 0.5 * F.mse_loss(prog_pred.float().squeeze(-1), b["prog"].float())

            # 2) representation geometry
            if model.split:
                for m in ("V", "W", "P"):
                    zs, zp = s_t["z_sh"][m].float(), s_t["z_pr"][m].float()
                    loss = loss + 0.015 * (ep_reg(zs) + ep_reg(zp))
                    zc = torch.cat([zs, zp], 1)
                    loss = loss + 0.05 * R.supply_hinge(q_read(zc), k_read(s_t["h"][m], zc))
                    loss = loss + 0.15 * decorrelation(s_t["h_sh"][m].float(), s_t["h_pr"][m].float())
                # L: rank-safe (40 prompts cannot fill a 96-D isotropic Gaussian) -> decorrelation + CalibLayer only
                hL_sh, hL_pr = pick(lang["h_sh"], lang_idx).float(), pick(lang["h_pr"], lang_idx).float()
                zL_sh = pick(lang["z_sh"], lang_idx).float()
                loss = loss + 0.15 * decorrelation(hL_sh, hL_pr)
                q_l = q_read(zL_sh)
                for m in ("V", "W", "P"):  # bidirectional cross-modal supply hinges on the shared block
                    q_m = q_read(s_t["z_sh"][m])
                    loss = loss + 0.05 * R.supply_hinge(q_l, k_read(s_t["h_sh"][m], s_t["z_sh"][m]))
                    loss = loss + 0.05 * R.supply_hinge(q_m, k_read(hL_sh, zL_sh))
            else:
                for m in ("V", "W", "P"):
                    zm = s_t["z"][m].float()
                    loss = loss + 0.02 * ep_reg(zm)
                    loss = loss + 0.05 * R.supply_hinge(q_read(zm), k_read(s_t["h"][m], zm))

            # 3) language grounding + actions
            zl = pick(lang["z_sh"], lang_idx).float() if lang is not None else None
            zl_cands = lang["z_sh"][:, :n_tasks].float() if lang is not None else None
            true_dz = zsh_f - zsh_t
            tgt_dz = true_dz.detach()

            def act_loss(pa):
                return F.mse_loss(pa, act_gt) + 0.35 * F.l1_loss(pa, act_gt)

            def nce(logits):
                return F.cross_entropy(logits[real], tid[real]) if bool(real.any()) else logits.sum() * 0.0

            if mode == "visual_only":
                loss = loss + 2.0 * act_loss(model.predict_actions(zfull_t, true_dz))
                loss = loss + 3.0 * act_loss(model.predict_actions(zfull_t, torch.zeros_like(true_dz)))
            elif mode == "static_align":
                pred_s = model.static_l2s(zl)
                loss = loss + 1.0 * (1.0 - F.cosine_similarity(pred_s, zsh_t, dim=1).mean()) + 0.5 * linear_cka_loss(pred_s, zsh_t)
                cand_s = model.static_l2s(zl_cands)                                   # (B|1, 40, 288)
                loss = loss + 0.3 * nce(F.cosine_similarity(cand_s, zsh_t.unsqueeze(1), dim=-1) / NCE_TEMP)
                loss = loss + 2.0 * act_loss(model.predict_actions(zfull_t, true_dz))
                loss = loss + 3.0 * act_loss(model.predict_actions(zfull_t, pred_s - zsh_t))
            elif model.has_tangent:
                pred_dz = model.predict_intent(zsh_t, zl).float()
                cos_l = 1.0 - F.cosine_similarity(pred_dz, tgt_dz, dim=1).mean()
                loss = loss + 1.5 * cos_l + 0.6 * linear_cka_loss(pred_dz, tgt_dz) + 0.5 * (pred_dz - tgt_dz).pow(2).mean()
                cand = model.predict_intent(zsh_t, zl_cands)                          # (B, 40, 288), same state
                loss = loss + 0.3 * nce(F.cosine_similarity(cand, tgt_dz.unsqueeze(1), dim=-1) / NCE_TEMP)
                pp = prog_pred.float().detach() if prog_pred is not None else None
                loss = loss + 2.0 * act_loss(model.predict_actions(zfull_t, true_dz, pp))
                loss = loss + 3.0 * act_loss(model.predict_actions(zfull_t, pred_dz, pp))
            elif mode == "lang_bc":
                # action loss only (total action weight 5.0 == 2.0 + 3.0 of the tangent modes)
                pp = prog_pred.float().detach() if prog_pred is not None else None
                loss = loss + 5.0 * act_loss(model.predict_actions(zfull_t, model.predict_intent(zsh_t, zl), pp))

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"  [{mode}] step {step:5d} loss={float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)

    info = {
        "train_sec": round(time.time() - t0, 2),
        "params_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "params_frozen_siglip": frozen_siglip_params(),
        "null_prompt_dropout": p_null,
    }
    return model, info


# ----------------------------------------------------------------------------- offline evaluation
def _rank(scores, gt):
    """Pessimistic rank of the ground-truth column (ties count against it)."""
    s_gt = scores.gather(1, gt.unsqueeze(1))
    return (scores > s_gt).sum(1) + (scores == s_gt).sum(1) - 1


def _r(x, n=4):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, n)


@torch.no_grad()
def eval_offline(model: BiSDTangentJEPAv6, bundle: LiberoCleanBundle, bank: dict, device, bs=128):
    model.eval()
    n_tasks = len(bundle.task_prompts)
    null_idx = n_tasks
    tangent_space = model.mode in ("static_align", "tangent_memoryless", "bisd_v6")
    LT = bank_lang_table(bank, bundle.task_prompts + [NULL_PROMPT], device) if model.use_lang else None

    # pre-registered paraphrases (EVAL-ONLY block) for tasks present in this dataset
    pmap = {norm_prompt(k): norm_prompt(v) for k, v in eval_paraphrase_map().items()}
    p_lookup = torch.full((n_tasks,), -1, dtype=torch.long, device=device)
    p_prompts = []
    for t, p in enumerate(bundle.task_prompts):
        if p in pmap:
            p_lookup[t] = len(p_prompts)
            p_prompts.append(pmap[p])
    PT = bank_lang_table(bank, p_prompts, device) if (p_prompts and model.use_lang) else None

    # latency (trainable path only; SigLIP features come from the bank), batch size 1
    b1 = bundle.sample_batch("test", 1, device, indices=[0], need_hist=model.use_history)
    LT1 = bank_lang_table(bank, [bundle.task_prompts[int(b1["task_id"])]], device)
    idx0 = torch.zeros(1, dtype=torch.long, device=device)
    for _ in range(5):
        model.policy_step(b1["img_t"], b1["wimg_t"], b1["st_t"], b1["img_hist"], b1["st_hist"], LT1, idx0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        model.policy_step(b1["img_t"], b1["wimg_t"], b1["st_t"], b1["img_hist"], b1["st_hist"], LT1, idx0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) / 50.0 * 1000.0

    buf = {k: [] for k in ("int", "tdz", "act", "gt", "null", "long", "prog", "V", "W", "P", "L",
                           "rk_tan", "rk_act", "rk_tan_p", "rk_act_p")}
    n_test = len(bundle.splits["test"])
    for s in range(0, n_test, bs):
        idx = list(range(s, min(n_test, s + bs)))
        B = len(idx)
        ar = torch.arange(B, device=device)
        b = bundle.sample_batch("test", B, device, indices=idx, need_hist=model.use_history)
        hh, pp = model.encode_history(b["img_hist"], b["st_hist"]) if model.use_history else (None, None)
        st = model.encode_state(b["img_t"], b["wimg_t"], b["st_t"])
        sf = model.encode_state(b["img_f"], b["wimg_f"], b["st_f"])
        zsh_t, zfull_t = st["z_sh_state"], st["z_full"]
        true_dz = sf["z_sh_state"] - zsh_t
        tid, act_gt = b["task_id"], b["act"]
        if model.use_lang:
            lang = model.encode_lang(*LT, h_hist=hh)
            ints = model.predict_intent(zsh_t, lang["z_sh"].expand(B, -1, -1))       # (B, 41, 288)
            acts = model.predict_actions(zfull_t, ints, pp)                           # (B, 41, 10, 7)
            int_gt, act_pr, act_null = ints[ar, tid], acts[ar, tid], acts[:, null_idx]
            buf["L"].append(lang["h"].expand(B, -1, -1)[ar, tid].float().cpu())
            sc_tan = F.cosine_similarity(ints[:, :n_tasks], true_dz.unsqueeze(1), dim=-1)
            sc_act = -(acts[:, :n_tasks] - act_gt.unsqueeze(1)).pow(2).flatten(2).mean(-1)
            buf["rk_tan"].append(_rank(sc_tan, tid).cpu())
            buf["rk_act"].append(_rank(sc_act, tid).cpu())
            if PT is not None:
                pj = p_lookup[tid]
                has = pj >= 0
                if bool(has.any()):
                    pl = model.encode_lang(*PT, h_hist=hh)
                    pint = model.predict_intent(zsh_t, pl["z_sh"].expand(B, -1, -1))
                    pact = model.predict_actions(zfull_t, pint, pp)
                    pjc = pj.clamp(min=0)
                    sc_tan_p, sc_act_p = sc_tan.clone(), sc_act.clone()
                    sc_tan_p[ar, tid] = F.cosine_similarity(pint[ar, pjc], true_dz, dim=-1)
                    sc_act_p[ar, tid] = -(pact[ar, pjc] - act_gt).pow(2).flatten(1).mean(-1)
                    buf["rk_tan_p"].append(_rank(sc_tan_p, tid)[has].cpu())
                    buf["rk_act_p"].append(_rank(sc_act_p, tid)[has].cpu())
        else:
            int_gt = torch.zeros_like(zsh_t)
            act_pr = model.predict_actions(zfull_t, int_gt, pp)
            act_null = act_pr
        buf["int"].append(int_gt.float().cpu()); buf["tdz"].append(true_dz.float().cpu())
        buf["act"].append(act_pr.float().cpu()); buf["gt"].append(act_gt.float().cpu())
        buf["null"].append(act_null.float().cpu())
        buf["long"].append(b["long_h"].cpu()); buf["prog"].append(b["prog"].cpu())
        for m in ("V", "W", "P"):
            buf[m].append(st["h"][m].float().cpu())

    cat = lambda k: torch.cat(buf[k], 0) if buf[k] else None
    int_all, tdz, act_pr, act_gt, act_null = cat("int"), cat("tdz"), cat("act"), cat("gt"), cat("null")
    long_h, prog = cat("long"), cat("prog")
    late = long_h & (prog >= 0.45)

    def rk_stats(key):
        r = cat(key)
        if r is None or len(r) == 0:
            return None, None, 0
        return _r((r < 1).float().mean() * 100.0, 2), _r((r < 5).float().mean() * 100.0, 2), int(len(r))

    r1, r5, _ = rk_stats("rk_tan") if tangent_space else (None, None, 0)
    a1, a5, _ = rk_stats("rk_act")
    p1, p5, n_p = rk_stats("rk_tan_p") if tangent_space else (None, None, 0)
    pa1, pa5, n_pa = rk_stats("rk_act_p")
    null_diff = (act_pr - act_null).flatten(1).norm(dim=1).mean()
    res = {
        "eval_split": "test",
        "n_test_frames": int(n_test),
        "latency_ms_trainable": _r(lat_ms, 2),
        "val_tangent_cos": _r(F.cosine_similarity(int_all, tdz, dim=1).mean()) if tangent_space else None,
        "val_tangent_cka": _r(M.linear_cka(int_all, tdz)) if tangent_space else None,
        "action_mse_all": _r(F.mse_loss(act_pr, act_gt), 5),
        "action_mse_l10_late": _r(F.mse_loss(act_pr[late], act_gt[late]), 5) if bool(late.any()) else None,
        "action_dir_cos": _r(F.cosine_similarity(act_pr[:, 0, :3], act_gt[:, 0, :3], dim=1).mean()),
        "grip_acc_pct": _r(((act_pr[:, :5, 6] > 0) == (act_gt[:, :5, 6] > 0)).float().mean() * 100.0, 2),
        "ret_40_r1": r1, "ret_40_r5": r5,                      # tangent-space retrieval, ALL test frames
        "ret_40_act_r1": a1, "ret_40_act_r5": a5,              # action-space retrieval (defined for lang_bc too)
        "ret_paraphrase_r1": p1, "ret_paraphrase_r5": p5,
        "ret_paraphrase_act_r1": pa1, "ret_paraphrase_act_r5": pa5,
        "n_paraphrase_tasks_matched": int((p_lookup >= 0).sum()), "n_paraphrase_frames": max(n_p, n_pa),
        "null_prompt_action_diff": _r(null_diff, 5),
        "null_prompt_action_diff_rel": _r(null_diff / act_pr.flatten(1).norm(dim=1).mean().clamp(min=1e-8), 4),
    }
    for m in ("V", "W", "P", "L"):
        hm = cat(m)
        res[f"rankme_{m}"] = _r(M.rankme(hm), 2) if hm is not None else None
    res.update(eval_cf_diagnostic(model, bundle, bank, device, bs=bs))
    return res


# ----------------------------------------------------------------------------- CLI
def collect_bank_prompts(task_prompts: list[str], extra_file: str | None = None) -> list[str]:
    prompts = list(task_prompts) + [NULL_PROMPT] + list(eval_probe_prompts())
    if extra_file:
        prompts += [ln.strip() for ln in Path(extra_file).read_text().splitlines() if ln.strip()]
    return list(dict.fromkeys(norm_prompt(p) for p in prompts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, choices=MODES)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--null-drop", type=float, default=None, help="default: 0.1 for bisd_v6, 0 otherwise")
    ap.add_argument("--data-cache", type=str, default=str(DATA_CACHE))
    ap.add_argument("--ckpt-dir", type=str, default=str(CKPT_DIR))
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--bank", type=str, default=str(BANK_PATH))
    ap.add_argument("--build-bank-only", action="store_true")
    ap.add_argument("--extra-prompts-file", type=str, default=None,
                    help="one prompt per line (e.g. output of eval_libero_v6_mujoco.py --dump-prompts)")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = Path(args.bank)
    bundle = LiberoCleanBundle(Path(args.data_cache))
    prompts = collect_bank_prompts(bundle.task_prompts, args.extra_prompts_file)

    if args.build_bank_only:
        bank = ensure_bank(prompts, bank_path, device=device, allow_build=True)
        print(f"[bank] OK: {len(bank)} prompts in {bank_path} (required {len(prompts)}).", flush=True)
        return
    if args.mode is None:
        ap.error("--mode is required unless --build-bank-only")

    bank = ensure_bank(prompts, bank_path, device=device, allow_build=True)
    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        key = f"{args.mode}_s{seed}"
        print(f"\n>>> [LIBERO-V6-SigLIP] {key} steps={args.steps} bs={args.bs}", flush=True)
        model, info = train(bundle, bank, args.mode, steps=args.steps, bs=args.bs, seed=seed, lr=args.lr,
                            null_drop=args.null_drop, device=device)
        torch.save({
            "mode": args.mode, "seed": seed, "steps": args.steps, "state_dict": model.state_dict(),
            "model_cfg": {"dim": 192, "zdim": 192, "k_rank": 16, "siglip_dim": SIGLIP_DIM},
            "task_prompts": bundle.task_prompts, "null_prompt": NULL_PROMPT,
            "state_mu": bundle.state_mu, "state_sd": bundle.state_sd,
            "siglip": {"name": SIGLIP_NAME, "max_len": SIGLIP_MAX_LEN, "bank_path": str(bank_path)},
            "hist": {"len": HIST_LEN, "stride": HIST_STRIDE}, "tau": TAU,
        }, ckpt_dir / f"{key}.pt")
        res = {"mode": args.mode, "seed": seed, "steps": args.steps, "bs": args.bs, **info}
        if not args.no_eval:
            res.update(eval_offline(model, bundle, bank, device))
        (out_dir / f"{key}.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({key: res}), flush=True)
    print(f"=== LIBERO-V6 {args.mode} COMPLETE ===", flush=True)


# =====================================================================================================
# === EVAL-ONLY DIAGNOSTIC PROBES ===
# Everything below is read ONLY by eval_offline() and by the bank builder (to precompute SigLIP
# features). Neither the model nor train() reads any of it. Strings are pre-registered and fixed.
# =====================================================================================================

# Fixed clean paraphrases of the 10 LIBERO-Goal tasks (original -> paraphrase).
EVAL_GOAL_PARAPHRASES = {
    "open the middle drawer of the cabinet": "pull open the cabinet's middle drawer",
    "put the bowl on the stove": "place the bowl onto the stove",
    "put the wine bottle on top of the cabinet": "place the wine bottle onto the top of the cabinet",
    "open the top drawer and put the bowl inside": "pull open the top drawer, then place the bowl in it",
    "put the bowl on top of the cabinet": "place the bowl onto the top of the cabinet",
    "push the plate to the front of the stove": "slide the plate forward to the front of the stove",
    "put the cream cheese in the bowl": "place the cream cheese into the bowl",
    "turn on the stove": "switch the stove on",
    "put the bowl on the plate": "place the bowl onto the plate",
    "put the wine bottle on the rack": "place the wine bottle onto the rack",
}

# Counterfactual probes: antonym pair (same object, opposite verb/direction) vs. control pair
# (same verb, different object). Reported honestly, whatever the number is.
EVAL_CF_ANTONYM_PAIRS = [
    ("open_close", "open the middle drawer of the cabinet", "close the middle drawer of the cabinet"),
    ("turn_on_off", "turn on the stove", "turn off the stove"),
    ("pick_up_put_down", "pick up the black bowl", "put down the black bowl"),
    ("put_on_remove", "put the bowl on the plate", "remove the bowl from the plate"),
    ("left_right", "move the black bowl to the left", "move the black bowl to the right"),
    ("top_bottom", "put the black bowl in the top drawer of the cabinet",
     "put the black bowl in the bottom drawer of the cabinet"),
]
EVAL_CF_CONTROL_PAIRS = [
    ("open_close", "open the middle drawer of the cabinet", "open the top drawer of the cabinet"),
    ("turn_on_off", "turn on the stove", "turn on the microwave"),
    ("pick_up_put_down", "pick up the black bowl", "pick up the plate"),
    ("put_on_remove", "put the bowl on the plate", "put the bowl on the stove"),
    ("left_right", "move the black bowl to the left", "move the plate to the left"),
    ("top_bottom", "put the black bowl in the top drawer of the cabinet",
     "put the cream cheese in the top drawer of the cabinet"),
]


def eval_paraphrase_map() -> dict:
    return dict(EVAL_GOAL_PARAPHRASES)


def eval_probe_prompts() -> list[str]:
    out = list(EVAL_GOAL_PARAPHRASES.values())
    for _, a, b in EVAL_CF_ANTONYM_PAIRS + EVAL_CF_CONTROL_PAIRS:
        out += [a, b]
    return out


@torch.no_grad()
def eval_cf_diagnostic(model, bundle, bank, device, bs=128) -> dict:
    """Swap the instruction for each pair member at the SAME test state (all test frames) and count
    sign reversals of the commanded EEF translation (mean of first 5 steps) and of the intent vector."""
    pairs = {"antonym": EVAL_CF_ANTONYM_PAIRS, "control": EVAL_CF_CONTROL_PAIRS}
    prompts = list(dict.fromkeys(norm_prompt(p) for _, a, b in pairs["antonym"] + pairs["control"] for p in (a, b)))
    pid = {p: i for i, p in enumerate(prompts)}

    def siglip_cos(a, b):
        return _r(F.cosine_similarity(bank[norm_prompt(a)]["pool"].float(), bank[norm_prompt(b)]["pool"].float(), dim=0))

    if not model.use_lang:  # language ignored -> identical outputs for every prompt
        per = {kind: {lab: {"a": a, "b": b, "motor_rev": 0.0, "latent_rev": 0.0, "siglip_pool_cos": siglip_cos(a, b)}
                      for lab, a, b in lst} for kind, lst in pairs.items()}
        return {"cf_antonym_motor_rev": 0.0, "cf_control_motor_rev": 0.0, "cf_delta_over_control": 0.0,
                "cf_antonym_latent_rev": 0.0, "cf_control_latent_rev": 0.0, "cf_per_pair": per}

    PT = bank_lang_table(bank, prompts, device)
    xyz_all, int_all = [], []
    n_test = len(bundle.splits["test"])
    for s in range(0, n_test, bs):
        idx = list(range(s, min(n_test, s + bs)))
        B = len(idx)
        b = bundle.sample_batch("test", B, device, indices=idx, need_hist=model.use_history)
        hh, pp = model.encode_history(b["img_hist"], b["st_hist"]) if model.use_history else (None, None)
        st = model.encode_state(b["img_t"], b["wimg_t"], b["st_t"])
        lang = model.encode_lang(*PT, h_hist=hh)
        ints = model.predict_intent(st["z_sh_state"], lang["z_sh"].expand(B, -1, -1))
        acts = model.predict_actions(st["z_full"], ints, pp)
        xyz_all.append(acts[:, :, :5, :3].mean(2).float().cpu())
        int_all.append(ints.float().cpu())
    xyz, ints = torch.cat(xyz_all, 0), torch.cat(int_all, 0)

    per, agg = {}, {}
    for kind, lst in pairs.items():
        per[kind], m_list, l_list = {}, [], []
        for lab, a, b in lst:
            ia, ib = pid[norm_prompt(a)], pid[norm_prompt(b)]
            m_rev = float((F.cosine_similarity(xyz[:, ia], xyz[:, ib], dim=-1) < 0).float().mean() * 100.0)
            l_rev = float((F.cosine_similarity(ints[:, ia], ints[:, ib], dim=-1) < 0).float().mean() * 100.0)
            per[kind][lab] = {"a": a, "b": b, "motor_rev": _r(m_rev, 1), "latent_rev": _r(l_rev, 1),
                              "siglip_pool_cos": siglip_cos(a, b)}
            m_list.append(m_rev); l_list.append(l_rev)
        agg[kind] = (float(np.mean(m_list)), float(np.mean(l_list)))
    return {
        "cf_antonym_motor_rev": _r(agg["antonym"][0], 1),
        "cf_control_motor_rev": _r(agg["control"][0], 1),
        "cf_delta_over_control": _r(agg["antonym"][0] - agg["control"][0], 1),
        "cf_antonym_latent_rev": _r(agg["antonym"][1], 1),
        "cf_control_latent_rev": _r(agg["control"][1], 1),
        "cf_per_pair": per,
    }
# === END EVAL-ONLY DIAGNOSTIC PROBES ===


if __name__ == "__main__":
    main()
