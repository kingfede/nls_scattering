"""Coefficients of the magnetic operator

    H u = -grad_b . (A(x) grad_b u) + V(x) u,     grad_b = grad - i b(x),

in dimension d = 3, following the example class of Section 1 of
D'Ancona-Ferri ("Profile theory and scattering for a nonlinear Schroedinger
equation with variable coefficients"):

    A(x) = a(r) I,   a(r) = 1 + K chi( log<r/ell> / L ),
    b(x) = eta rho(r) (-x2, x1, 0),
    V(x) = V0 zeta(r),

with chi, rho, zeta smooth nonincreasing cut-offs, r = |x|. The length ``ell``
is a harmless rescaling of the paper's family (all the hypotheses (M1)-(M6) are
scale invariant except the size of eta, which scales like 1/length^2).

All functions take and return torch tensors, so derivatives of any order can be
taken with autograd (see ``radial_derivatives``).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch


def _h(t: torch.Tensor) -> torch.Tensor:
    """exp(-1/t) for t > 0, 0 otherwise (C-infinity)."""
    tc = torch.clamp(t, min=1e-2)
    return torch.where(t > 0, torch.exp(-1.0 / tc), torch.zeros_like(t))


def smooth_step(t: torch.Tensor, t0: float, t1: float) -> torch.Tensor:
    """C-infinity nonincreasing step: 1 for t <= t0, 0 for t >= t1."""
    u = (t - t0) / (t1 - t0)
    hu, hv = _h(1.0 - u), _h(u)
    return hu / (hu + hv)


@dataclass
class Coefficients:
    """Parameters of A, b, V (all radial except b, which is axisymmetric)."""

    K: float = 0.1        # sup a - 1  (= ||A - I||_inf)
    L: float = 5.0        # logarithmic width of the metric transition
    ell: float = 0.05     # inner length scale of the metric profile
    eta: float = 0.0      # magnetic strength; curvature B12 = 2 eta near 0
    ell_b: float = 4.0    # magnetic potential vanishes for r >= ell_b
    V0: float = 0.0       # height of the repulsive potential
    ell_V: float = 3.0    # V vanishes for r >= ell_V

    # --- radial profiles -------------------------------------------------
    def a(self, r: torch.Tensor) -> torch.Tensor:
        t = 0.5 * torch.log1p((r / self.ell) ** 2) / self.L   # log<r/ell>/L
        return 1.0 + self.K * smooth_step(t, 0.0, 1.0)

    def rho(self, r: torch.Tensor) -> torch.Tensor:
        return smooth_step(r / self.ell_b, 0.5, 1.0)

    def zeta(self, r: torch.Tensor) -> torch.Tensor:
        return smooth_step(r / self.ell_V, 0.3, 1.0)

    def V(self, r: torch.Tensor) -> torch.Tensor:
        return self.V0 * self.zeta(r)

    # --- geometry --------------------------------------------------------
    @property
    def metric_support(self) -> float:
        """Radius outside which a == 1 (log<r/ell> = L)."""
        import math
        return self.ell * math.sqrt(math.expm1(2 * self.L))

    @property
    def support_radius(self) -> float:
        return max(self.metric_support, self.ell_b, self.ell_V)

    def to_dict(self) -> dict:
        return asdict(self)


def radial_derivatives(fn, r: torch.Tensor, order: int) -> list[torch.Tensor]:
    """[f, f', ..., f^(order)] of a radial profile, by autograd (float64)."""
    r = r.detach().to(torch.float64).requires_grad_(True)
    out = [fn(r)]
    cur = out[0]
    for _ in range(order):
        (g,) = torch.autograd.grad(cur.sum(), r, create_graph=True)
        out.append(g)
        cur = g
    return [o.detach() for o in out]
