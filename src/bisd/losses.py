"""BiSD-JEPA objective (Sec. 4, Algorithm 1) and the JEPA baselines it is compared to.

A batch is a dict  {pair_type: {modality: [view_1, view_2, ...]}}.  Every
pair type (e.g. "VT" from CC3M/CC12M, "VA" from VGGSound, "TA" from AudioCaps)
activates the intra-modal terms of its modalities and the cross-modal terms of
its ordered pairs.  No sample needs all modalities.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from . import readouts as R
from .sigreg import SIGReg


@dataclass
class LossConfig:
    method: str = "bisd"            # bisd | joint_sigreg | joint_vicreg | sadl_cross | lejepa | lejepa_sadl
    lambda_d: float = 0.05          # demand regularizer weight
    lambda_s: float = 0.01          # supply hinge weight (SADL default)
    lambda_perp: float = 0.1        # shared/private decorrelation weight
    gamma: float = 1.0
    rho: float = 0.1
    use_intra: bool = True
    use_cross_hinge: bool = True
    cross_supply_full: bool = False  # ablation: measure cross supply on full H instead of H_sh
    use_decor: bool = True
    calibrate: bool = True
    pooled_demand: bool = False      # ablation: Joint (pooled) SIGReg instead of per-modality
    hinge_directions: list = field(default_factory=list)  # e.g. ["V->A"]; empty = all ordered pairs
    num_slices: int = 256


def calib(z: torch.Tensor) -> torch.Tensor:
    """Scale calibration  Z~ = Z / sqrt(e_Z)  (gradient flows through e_Z)."""
    return z / R.energy(z).sqrt()


def view_prediction(zs: list[torch.Tensor]) -> torch.Tensor:
    """LeJEPA view prediction: every view predicts the mean view embedding."""
    center = torch.stack(zs).mean(0)
    return torch.stack([(z - center).pow(2).sum(1).mean() for z in zs]).mean()


def decorrelation(h_sh: torch.Tensor, h_pr: torch.Tensor) -> torch.Tensor:
    """C_perp: squared Frobenius norm of the normalized shared/private cross-covariance."""
    a = h_sh.float() - h_sh.float().mean(0)
    b = h_pr.float() - h_pr.float().mean(0)
    a = a / (a.std(0) + 1e-4)
    b = b / (b.std(0) + 1e-4)
    c = a.T @ b / a.shape[0]
    return c.pow(2).sum() / (c.shape[0] * c.shape[1])


def vicreg_terms(z: torch.Tensor) -> torch.Tensor:
    z = z.float() - z.float().mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var = torch.relu(1.0 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return 25.0 * var + off.pow(2).sum() / z.shape[1]


class BiSDLoss(torch.nn.Module):
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg
        self.sigreg = SIGReg(num_slices=cfg.num_slices)

    # ------------------------------------------------------------------ helpers
    def _demand_reg(self, z):
        return self.sigreg(z)

    def _q(self, z):
        d_val = self.sigreg(z.detach())
        d_zero = self.sigreg.zero_value(*z.shape, z.device)
        return R.demand(z, d_val, d_zero, self.cfg.gamma)

    def _k(self, h, z):
        return R.supply(h, z, self.cfg.gamma, self.cfg.rho)

    # ------------------------------------------------------------------ forward
    def forward(self, model, batch: dict) -> tuple[torch.Tensor, dict]:
        cfg = self.cfg
        method = cfg.method
        split = model.split_ratio is not None
        total = torch.zeros((), device=next(model.parameters()).device)
        logs: dict[str, float] = {}
        pooled = []

        def add(name, val, w=1.0):
            nonlocal total
            total = total + w * val
            logs[name] = logs.get(name, 0.0) + float(val.detach())

        for ptype, sub in batch.items():
            outs = {}
            for m, views in sub.items():
                vs = [model.project(m, model.encode(m, v)) for v in views]
                cal = calib if (cfg.calibrate and method == "bisd") else (lambda z: z)
                zsh = [cal(o["z_sh"]) for o in vs]
                zpr = [cal(o["z_pr"]) for o in vs] if split else None
                outs[m] = {"o": vs[0], "zsh": zsh[0], "zpr": zpr[0] if split else None}
                # intra-modal prediction on both blocks
                add(f"pred/{m}", view_prediction(zsh))
                if split:
                    add(f"pred/{m}", view_prediction(zpr))
                # demand regularization
                if method in ("joint_sigreg", "joint_vicreg") or (method == "bisd" and cfg.pooled_demand):
                    pooled.append(zsh[0])
                    if split:
                        pooled.append(zpr[0])
                elif method in ("bisd", "sadl_cross", "lejepa", "lejepa_sadl"):
                    n_mod = max(len(model.modalities), 1)
                    w = cfg.lambda_d / (n_mod if method == "bisd" else 1)
                    add(f"sigreg/{m}", self._demand_reg(zsh[0]), w)
                    if split:
                        add(f"sigreg/{m}", self._demand_reg(zpr[0]), w)
                # intra-modal supply hinge (full H, concatenated Z)
                if method in ("bisd", "sadl_cross", "lejepa_sadl") and cfg.use_intra:
                    o = vs[0]
                    z_full = torch.cat([zsh[0], zpr[0]], 1) if split else zsh[0]
                    q = self._q(z_full)
                    k = self._k(o["h"], z_full)
                    add(f"s_intra/{m}", R.supply_hinge(q, k), cfg.lambda_s)
                    logs[f"q/{m}"], logs[f"k/{m}"] = q.item(), k.detach().item()
                # shared/private decorrelation
                if method == "bisd" and split and cfg.use_decor:
                    add(f"decor/{m}", decorrelation(vs[0]["h_sh"], vs[0]["h_pr"]), cfg.lambda_perp)

            if method in ("lejepa", "lejepa_sadl"):
                continue
            # cross-modal prediction and bidirectional supply hinge
            mods = list(sub)
            for a in mods:
                for b in mods:
                    if a == b or f"{a}->{b}" not in model.cross:
                        continue
                    pred = model.cross[f"{a}->{b}"](outs[a]["zsh"])
                    add(f"cross/{a}->{b}", (pred - outs[b]["zsh"]).pow(2).sum(1).mean())
                    if method != "bisd" or not cfg.use_cross_hinge:
                        continue
                    if cfg.hinge_directions and f"{a}->{b}" not in cfg.hinge_directions:
                        continue
                    q = self._q(outs[a]["zsh"])                       # source shared demand
                    h_t = outs[b]["o"]["h"] if cfg.cross_supply_full else outs[b]["o"]["h_sh"]
                    k = self._k(h_t, outs[b]["zsh"])                  # target shared supply
                    add(f"s_cross/{a}->{b}", R.supply_hinge(q, k), cfg.lambda_s)
                    logs[f"active/{a}->{b}"] = float(k.detach() < q)

        if pooled:
            zp = torch.cat(pooled, 0)
            if method == "joint_vicreg":
                add("vicreg/pooled", vicreg_terms(zp), 1.0)
            else:
                add("sigreg/pooled", self._demand_reg(zp), cfg.lambda_d)
        logs["total"] = float(total.detach())
        return total, logs


def split_ratio_for(method: str, default: float | None) -> float | None:
    """Baselines other than BiSD-JEPA use a single, unsplit projector per modality."""
    return default if method == "bisd" else None
