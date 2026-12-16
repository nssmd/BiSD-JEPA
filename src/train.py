"""Pretrain a multimodal JEPA (BiSD-JEPA or a baseline) from a YAML config.

  python train.py --config configs/demo_synthetic.yaml --method bisd --out runs/demo_bisd
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml

from bisd.data import SyntheticMultimodal
from bisd.losses import BiSDLoss, LossConfig, split_ratio_for
from bisd.models import MultimodalJEPA


def load_cfg(path, overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for kv in overrides or []:
        key, val = kv.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def ordered_pairs(pair_types):
    pairs = []
    for pt in pair_types:
        for a in pt:
            for b in pt:
                if a != b and (a, b) not in pairs:
                    pairs.append((a, b))
    return pairs


def build(cfg, method):
    pair_types = cfg["data"]["pair_types"]
    model = MultimodalJEPA(
        cfg["model"]["encoders"],
        proj_hidden=cfg["model"].get("proj_hidden", 2048),
        proj_dim=cfg["model"].get("proj_dim", 512),
        split_ratio=split_ratio_for(method, cfg["model"].get("split_ratio", 0.5)),
        pred_hidden=cfg["model"].get("pred_hidden", 1024),
        pairs=ordered_pairs(pair_types),
    )
    lcfg = LossConfig(method=method, **cfg.get("loss", {}))
    return model, BiSDLoss(lcfg)


def make_data(cfg, seed):
    d = cfg["data"]
    if d["kind"] == "synthetic":
        return SyntheticMultimodal(modalities=d["modalities"], seed=seed, **d.get("synthetic", {}))
    from bisd.data_real import PairedShardLoader  # real datasets (CC3M/CC12M, VGGSound, AudioCaps)
    return PairedShardLoader(d)


def train(cfg, method, out, seed=0, log_every=50):
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model, loss_fn = build(cfg, method)
    data = make_data(cfg, seed)
    t = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 0.05))
    steps, warm = t["steps"], max(1, int(t.get("warmup_frac", 0.05) * t["steps"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    history = []
    t0 = time.time()
    for step in range(steps):
        batch = data.batch(t["batch_size"], cfg["data"]["pair_types"])
        loss, logs = loss_fn(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            rec = {"step": step, "loss": logs["total"],
                   **{k: round(v, 4) for k, v in logs.items() if k.startswith(("s_cross", "s_intra", "active"))}}
            history.append(rec)
            print(f"[{method} seed={seed}] step {step:5d} loss {logs['total']:.4f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    torch.save({"model": model.state_dict(), "method": method, "cfg": cfg, "seed": seed}, out / "ckpt.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))
    return model, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default="bisd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", help="override config entries, e.g. loss.lambda_s=0.1")
    a = ap.parse_args()
    train(load_cfg(a.config, a.set), a.method, a.out, a.seed)


if __name__ == "__main__":
    main()
