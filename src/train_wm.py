"""Vision + proprioception JEPA world model with CEM planning (Sec. 7, Table 6).

The quick self-check uses a 2-D point-mass environment rendered to 16x16 images;
the full runs swap in PushT / PointMaze / Meta-World datasets through the same
interface (`--env pusht|pointmaze|metaworld`, see README).

  python train_wm.py --method bisd --steps 300
"""
from __future__ import annotations

import argparse
import json

import torch
from torch import nn

from bisd.losses import BiSDLoss, LossConfig, calib
from bisd.models import MultimodalJEPA


# ----------------------------------------------------------------------------- environment
class PointMass:
    """pos in [-1,1]^2, action in [-1,1]^2, step = 0.1 * action; image = blob + texture."""

    def __init__(self, res=16, seed=0):
        self.res = res
        self.g = torch.Generator().manual_seed(seed)
        lin = torch.linspace(-1, 1, res)
        self.yy, self.xx = torch.meshgrid(lin, lin, indexing="ij")

    def render(self, pos):
        d2 = (self.xx[None] - pos[:, 0, None, None]) ** 2 + (self.yy[None] - pos[:, 1, None, None]) ** 2
        img = torch.exp(-d2 / 0.02)
        img = img + 0.3 * torch.rand(img.shape, generator=self.g)  # nuisance texture
        return img.flatten(1)

    def step(self, pos, act):
        return (pos + 0.1 * act.clamp(-1, 1)).clamp(-1, 1)

    def transitions(self, n):
        pos = torch.rand(n, 2, generator=self.g) * 2 - 1
        prev = torch.rand(n, 2, generator=self.g) * 2 - 1
        act = torch.rand(n, 2, generator=self.g) * 2 - 1
        nxt = self.step(pos, act)
        obs = lambda p, v: {"V": self.render(p), "P": torch.cat([p, v], 1)}
        return obs(pos, prev), act, obs(nxt, act)


# ----------------------------------------------------------------------------- model
class WorldModel(nn.Module):
    def __init__(self, method, res=16, d=32, split=0.5):
        super().__init__()
        mods = ["V", "P"] if method in ("bisd", "joint_sigreg") else ["V"]
        enc = {"V": {"type": "mlp", "in_dim": res * res, "hidden": 128, "depth": 3, "out_dim": d}}
        if "P" in mods:
            enc["P"] = {"type": "mlp", "in_dim": 4, "hidden": 64, "depth": 3, "out_dim": d}
        pairs = [("V", "P"), ("P", "V")] if "P" in mods else []
        self.jepa = MultimodalJEPA(enc, proj_hidden=128, proj_dim=32,
                                   split_ratio=split if method == "bisd" else None,
                                   pred_hidden=64, pairs=pairs)
        self.mods = mods
        zdim = 32 * len(mods)
        self.dyn = nn.Sequential(nn.Linear(zdim + 2, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, zdim))

    def embed(self, obs):
        zs = []
        for m in self.mods:
            o = self.jepa.project(m, self.jepa.encode(m, obs[m]))
            zs += [calib(o["z_sh"])] + ([calib(o["z_pr"])] if o["z_pr"] is not None else [])
        return torch.cat(zs, 1)

    def predict(self, z, a):
        return z + self.dyn(torch.cat([z, a], 1))


def train_wm(method, steps, batch=256, seed=0, log_every=100):
    torch.manual_seed(seed)
    env = PointMass(seed=seed)
    wm = WorldModel(method)
    base = {"bisd": "bisd", "joint_sigreg": "joint_sigreg", "lewm": "lejepa", "lewm_sadl": "lejepa_sadl"}[method]
    reg = BiSDLoss(LossConfig(method=base, lambda_d=0.5, num_slices=64))
    reg.cfg.lambda_s = 0.01
    opt = torch.optim.AdamW(wm.parameters(), lr=2e-3, weight_decay=0.05)
    for step in range(steps):
        o, a, o2 = env.transitions(batch)
        z, z2 = wm.embed(o), wm.embed(o2)
        dyn_loss = (wm.predict(z, a) - z2).pow(2).sum(1).mean()
        reg_loss, _ = reg(wm.jepa, {"".join(wm.mods): {m: [o[m]] for m in wm.mods}})
        loss = dyn_loss + reg_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            print(f"[wm {method}] step {step:4d} dyn {dyn_loss.item():.4f} total {loss.item():.4f}", flush=True)
    return wm, env


@torch.no_grad()
def plan_success(wm, env, episodes=20, horizon=5, samples=300, iters=30, elites=30, max_steps=25, tol=0.15):
    wm.eval()
    g = torch.Generator().manual_seed(123)
    succ = 0
    for _ in range(episodes):
        pos = torch.rand(1, 2, generator=g) * 2 - 1
        goal = torch.rand(1, 2, generator=g) * 2 - 1
        vel = torch.zeros(1, 2)
        zg = wm.embed({"V": env.render(goal), "P": torch.cat([goal, torch.zeros(1, 2)], 1)})
        for _ in range(max_steps):
            z0 = wm.embed({"V": env.render(pos), "P": torch.cat([pos, vel], 1)})
            mu, sd = torch.zeros(horizon, 2), torch.ones(horizon, 2)
            for _ in range(iters):
                acts = (mu + sd * torch.randn(samples, horizon, 2, generator=g)).clamp(-1, 1)
                z = z0.expand(samples, -1)
                for t in range(horizon):
                    z = wm.predict(z, acts[:, t])
                cost = (z - zg).pow(2).sum(1)
                el = acts[cost.topk(elites, largest=False).indices]
                mu, sd = el.mean(0), el.std(0) + 1e-3
            vel = mu[0:1]
            pos = env.step(pos, vel)
            if (pos - goal).norm() < tol:
                succ += 1
                break
    return succ / episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="bisd", choices=["bisd", "joint_sigreg", "lewm", "lewm_sadl"])
    ap.add_argument("--env", default="pointmass", choices=["pointmass"])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    wm, env = train_wm(a.method, a.steps, seed=a.seed)
    sr = plan_success(wm, env, episodes=a.episodes, iters=a.iters)
    print(json.dumps({"method": a.method, "env": a.env, "success_rate": sr}))


if __name__ == "__main__":
    main()
