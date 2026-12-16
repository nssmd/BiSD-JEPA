"""Scale-invariant supply/demand readouts (Sec. 3.1 of the paper).

All functions take a batch matrix U of shape (N, d) (samples are rows) and
return scalars in [0, 1]. Statistics are always computed in float32.
"""
from __future__ import annotations

import math

import torch

EPS = 1e-6


def _f32(u: torch.Tensor) -> torch.Tensor:
    return u.float() if u.dtype != torch.float32 else u


def energy(u: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Uncentered energy per coordinate e_U = max(||U||_F^2 / (N d), eps)."""
    u = _f32(u)
    n, d = u.shape
    return torch.clamp(u.pow(2).sum() / (n * d), min=eps)


def centered_cov(u: torch.Tensor) -> torch.Tensor:
    u = _f32(u)
    uc = u - u.mean(0, keepdim=True)
    return uc.T @ uc / u.shape[0]


def variation_fraction(u: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """f_U = tr(Sigma_U) / (d e_U) in [0, 1]; small values mean a dominant batch mean."""
    u = _f32(u)
    return torch.trace(centered_cov(u)) / (u.shape[1] * energy(u, eps))


def excitation(u: torch.Tensor, gamma: float = 1.0, eps: float = EPS) -> torch.Tensor:
    """F_exc(U) = logdet(I + gamma Sigma/e) / (m log(1 + gamma d / m)), m = min(d, N-1)."""
    u = _f32(u)
    n, d = u.shape
    m = max(min(d, n - 1), 1)
    sigma = centered_cov(u) / energy(u, eps)
    eye = torch.eye(d, device=u.device, dtype=u.dtype)
    num = torch.linalg.slogdet(eye + gamma * sigma)[1]
    return num / (m * math.log1p(gamma * d / m))


def transmission(h: torch.Tensor, z: torch.Tensor, gamma: float = 1.0,
                 rho: float = 0.1, eps: float = EPS) -> torch.Tensor:
    """Regularized CCA readout F_tr(H, Z) = logdet(I + gamma K^T K) / (m log(1 + gamma))."""
    h, z = _f32(h), _f32(z)
    n, dh = h.shape
    dz = z.shape[1]
    hc = h - h.mean(0, keepdim=True)
    zc = z - z.mean(0, keepdim=True)
    s_h = hc.T @ hc / n
    s_z = zc.T @ zc / n
    s_hz = hc.T @ zc / n
    tau_h = torch.clamp(torch.trace(s_h) / dh, min=eps)
    tau_z = torch.clamp(torch.trace(s_z) / dz, min=eps)
    a_h = s_h + rho * tau_h * torch.eye(dh, device=h.device)
    a_z = (s_z + rho * tau_z * torch.eye(dz, device=h.device)).detach()
    m = max(min(dh, dz, n - 1), 1)
    # det(I + g K^T K) = det(A_Z + g S_ZH A_H^{-1} S_HZ) / det(A_Z): Cholesky-based, no eigh
    inner = a_z + gamma * s_hz.T @ torch.linalg.solve(a_h, s_hz)
    num = torch.linalg.slogdet(inner)[1] - torch.linalg.slogdet(a_z)[1]
    return num / (m * math.log1p(gamma))


def regularizer_readout(d_value: torch.Tensor, d_zero: torch.Tensor) -> torch.Tensor:
    """F_reg(Z) = clip(1 - D(Z)/D(0), 0, 1)."""
    return torch.clamp(1.0 - d_value / torch.clamp(d_zero, min=EPS), 0.0, 1.0)


def demand(z: torch.Tensor, d_value: torch.Tensor, d_zero: torch.Tensor,
           gamma: float = 1.0) -> torch.Tensor:
    """q = sqrt(F_reg(sg Z) * F_exc(sg Z)); everything is detached."""
    z = z.detach()
    q_reg = regularizer_readout(d_value.detach(), d_zero.detach())
    q_exc = excitation(z, gamma)
    return torch.sqrt(torch.clamp(q_reg * q_exc, min=0.0))


def supply(h: torch.Tensor, z: torch.Tensor, gamma: float = 1.0, rho: float = 0.1) -> torch.Tensor:
    """k = min{F_exc(H), F_tr(H, sg Z)}; gradients reach H only."""
    return torch.minimum(excitation(h, gamma), transmission(h, z.detach(), gamma, rho))


def supply_hinge(q: torch.Tensor, k: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """[log(q + eps) - log(k + eps)]_+^2, active only when supply k < demand q."""
    return torch.relu(torch.log(q + eps) - torch.log(k + eps)).pow(2)
