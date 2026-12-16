"""SIGReg: sketched isotropic Gaussian regularization (LeJEPA).

Embeddings are projected onto random unit directions; each 1-D projection is
compared with N(0, 1) through the Epps-Pulley characteristic-function statistic
  EP = N * \int |phi_hat(t) - exp(-t^2/2)|^2 w(t) dt,  w(t) = exp(-t^2/2),
evaluated by trapezoidal quadrature on [0, t_max] (the integrand is even).
"""
from __future__ import annotations

import torch


class SIGReg(torch.nn.Module):
    def __init__(self, num_slices: int = 256, num_knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0.0, t_max, num_knots)
        w = torch.full((num_knots,), t_max / (num_knots - 1))
        w[0] = w[-1] = w[0] / 2
        self.register_buffer("t", t)
        self.register_buffer("w", 2.0 * w * torch.exp(-t.pow(2) / 2))  # x2 for even integrand
        self.register_buffer("target", torch.exp(-t.pow(2) / 2))

    def forward(self, z: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        z = z.float()
        n, d = z.shape
        a = torch.randn(d, self.num_slices, device=z.device, generator=generator)
        a = a / a.norm(dim=0, keepdim=True)
        proj = z @ a                                   # (N, S)
        xt = proj.unsqueeze(-1) * self.t               # (N, S, K)
        re = torch.cos(xt).mean(0)                     # empirical char. function, real part
        im = torch.sin(xt).mean(0)
        err = (re - self.target).pow(2) + im.pow(2)    # (S, K)
        return (err @ self.w).mean()

    @torch.no_grad()
    def zero_value(self, n: int, d: int, device) -> torch.Tensor:
        """D(0) for a shape-matched zero input, used by the F_reg readout."""
        return self.forward(torch.zeros(n, d, device=device))
