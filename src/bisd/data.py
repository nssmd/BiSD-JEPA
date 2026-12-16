"""Synthetic linear-Gaussian multimodal data (Sec. 3.3 and Appendix D).

x^(m) = A_m s + B_m p_m + C_m u_m + sigma_m * xi_m
  s   : shared latent (k)              -> predictable across modalities
  p_m : task-relevant private latent   -> modality specific, useful downstream
  u_m : high-variance nuisance         -> modality specific, view-invariant, useless downstream
  xi_m: noise, resampled for every view
Spectral asymmetry: each shared channel has a modality-specific gain, so every
modality is the stronger one on some channels and the weaker one on others.
"""
from __future__ import annotations

import torch


class SyntheticMultimodal:
    def __init__(self, modalities=("V", "T", "A"), k=8, r=4, n_nuis=4, in_dim=64,
                 nuisance_scale=3.0, noise=0.5, asym=3.0, view_noise=0.3, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.modalities = list(modalities)
        self.k, self.r, self.n_nuis, self.in_dim = k, r, n_nuis, in_dim
        self.noise, self.view_noise = noise, view_noise
        self.mix, self.gain = {}, {}
        for i, m in enumerate(self.modalities):
            q, _ = torch.linalg.qr(torch.randn(in_dim, in_dim, generator=g))
            # orthogonal columns: shared | private | nuisance
            a = q[:, :k]
            b = q[:, k:k + r]
            c = q[:, k + r:k + r + n_nuis]
            # modality-specific per-channel gains on shared channels (spectral asymmetry)
            phase = torch.arange(k) % len(self.modalities)
            gain = torch.where(phase == i, torch.full((k,), asym), torch.ones(k))
            self.gain[m] = gain
            self.mix[m] = (a * gain, b * 1.5, c * nuisance_scale)
        self.alpha = torch.randn(k, generator=g)
        self.beta = torch.randn(r, generator=g)
        self.g = g

    def sample_latents(self, n, generator=None):
        g = generator or self.g
        s = torch.randn(n, self.k, generator=g)
        p = {m: torch.randn(n, self.r, generator=g) for m in self.modalities}
        u = {m: torch.randn(n, self.n_nuis, generator=g) for m in self.modalities}
        return s, p, u

    def render(self, m, s, p, u, generator=None):
        g = generator or self.g
        a, b, c = self.mix[m]
        clean = s @ a.T + p[m] @ b.T + u[m] @ c.T
        return clean + self.noise * torch.randn(clean.shape, generator=g)

    def batch(self, n, pair_types=None, n_views=2):
        """Pairwise batches: {pair_type: {m: [views]}}; views share latents, resample noise."""
        pair_types = pair_types or ["".join(self.modalities)]
        out = {}
        for pt in pair_types:
            s, p, u = self.sample_latents(n)
            sub = {}
            for m in pt:
                base = self.render(m, s, p, u)
                sub[m] = [base + self.view_noise * torch.randn(base.shape, generator=self.g)
                          for _ in range(n_views)]
            out[pt] = sub
        return out

    def eval_set(self, n, seed=1234):
        g = torch.Generator().manual_seed(seed)
        s, p, u = self.sample_latents(n, g)
        xs = {m: self.render(m, s, p, u, g) for m in self.modalities}
        ys = {m: s @ self.alpha + p[m] @ self.beta for m in self.modalities}
        return xs, ys, s
