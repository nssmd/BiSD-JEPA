"""Build the full V/T/A architecture at a tiny width and take a few BiSD-JEPA steps
on random inputs (randomly initialized weights, no downloads).

  python smoke_arch.py --config configs/vta_tiny_smoke.yaml
"""
from __future__ import annotations

import argparse

import torch

from train import build, load_cfg


def random_batch(cfg, n):
    enc = cfg["model"]["encoders"]
    def sample(m):
        e = enc[m]
        if e["type"] == "vit":
            return torch.randn(n, e.get("in_ch", 3), *e["img"])
        if e["type"] == "text":
            ids = torch.randint(1, e["vocab"], (n, e["ctx"]))
            ids[:, -3:] = 0  # padding
            return ids
        return torch.randn(n, e["in_dim"])
    return {pt: {m: [sample(m), sample(m)] for m in pt} for pt in cfg["data"]["pair_types"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vta_tiny_smoke.yaml")
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    cfg = load_cfg(a.config, None)
    torch.manual_seed(0)
    model, loss_fn = build(cfg, "bisd")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"built BiSD-JEPA with encoders {list(model.encoders)}; {n_params/1e6:.2f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(a.steps):
        loss, logs = loss_fn(model, random_batch(cfg, cfg["train"]["batch_size"]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        hinges = {k: round(v, 4) for k, v in logs.items() if k.startswith("s_cross")}
        print(f"step {step} loss {loss.item():.4f} cross-hinges {hinges}")


if __name__ == "__main__":
    main()
