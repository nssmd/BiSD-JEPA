"""Evaluation metrics: collapse, effective rank, orthogonality, alignment, probes, retrieval."""
from __future__ import annotations

import torch

from . import readouts as R


def rankme(h: torch.Tensor, eps: float = 1e-7) -> float:
    """RankMe: exp(entropy of normalized singular values)."""
    s = torch.linalg.svdvals(h.float())
    p = s / (s.sum() + eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))


def collapsed(h: torch.Tensor, thr: float = 0.05) -> bool:
    """Seed-level collapse criterion: variation fraction f_H below threshold."""
    return float(R.variation_fraction(h)) < thr


def _orth(u: torch.Tensor) -> torch.Tensor:
    u = u.float() - u.float().mean(0)
    q, _ = torch.linalg.qr(u)
    return q


def principal_cosines(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosines of principal angles between the sample-space column spans of a and b."""
    return torch.linalg.svdvals(_orth(a).T @ _orth(b)).clamp(0, 1)


def mean_principal_cos(a, b) -> float:
    return float(principal_cosines(a, b).mean())


def subspace_error(h_sh: torch.Tensor, s: torch.Tensor) -> float:
    """Mean principal-angle sine between span(s) and span(h_sh) (sample space)."""
    c = principal_cosines(s, h_sh)
    return float(torch.sqrt(1 - c ** 2).mean())


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float() - x.float().mean(0)
    y = y.float() - y.float().mean(0)
    hsic = (x.T @ y).pow(2).sum()
    return float(hsic / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()))


def mutual_knn(x: torch.Tensor, y: torch.Tensor, k: int = 10) -> float:
    """Mutual k-NN alignment (Huh et al., 2024)."""
    def knn(z):
        z = torch.nn.functional.normalize(z.float(), dim=1)
        sim = z @ z.T
        sim.fill_diagonal_(-float("inf"))
        return sim.topk(k, dim=1).indices
    a, b = knn(x), knn(y)
    inter = [(len(set(a[i].tolist()) & set(b[i].tolist()))) / k for i in range(x.shape[0])]
    return float(sum(inter) / len(inter))


def ridge_probe_mse(h_tr, y_tr, h_te, y_te, lam: float = 1e-3) -> float:
    """Linear (ridge) probe risk on frozen features."""
    mu, sd = h_tr.mean(0), h_tr.std(0) + 1e-6
    a = torch.cat([(h_tr - mu) / sd, torch.ones(len(h_tr), 1)], 1)
    b = torch.cat([(h_te - mu) / sd, torch.ones(len(h_te), 1)], 1)
    w = torch.linalg.solve(a.T @ a + lam * len(a) * torch.eye(a.shape[1]), a.T @ y_tr)
    return float(((b @ w - y_te) ** 2).mean() / y_te.var())


def retrieval_r1(query: torch.Tensor, keys: torch.Tensor) -> float:
    q = torch.nn.functional.normalize(query.float(), dim=1)
    k = torch.nn.functional.normalize(keys.float(), dim=1)
    return float(((q @ k.T).argmax(1) == torch.arange(len(q))).float().mean())
