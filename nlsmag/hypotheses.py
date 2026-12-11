"""Numerical check of the hypotheses (M1)-(M6) of Theorem 1.3 for the radial
example class (A = a(r) I, b = eta rho(r)(-x2, x1, 0), V = V0 zeta(r)), d = 3.

For A = a(r) I one has (Section 1 of the paper)

  * Q has tangential eigenvalue 4a^2 - 2 a r a' and radial eigenvalue
    4a^2 + 2 a r a';  kappa = inf of both;
  * L(|x|^2/2) = q := d a + r a';  sigma = inf q;
  * L q = a((d^2-1) a'/r + (2d+1) a'' + r a''') + a'((d+1) a' + r a'');
  * mu   = sup |x|^2 ( (Lq)_+ + 2 <Ax, grad V>_+ ),  <Ax, grad V> = a r V';
  * beta = sup |x| |A B A x| = |eta| sup a^2 r^2 |2 rho + r rho'|;
  * (M6):  C_H mu + 4 sqrt(C_H) beta <= kappa / 2,   C_H = 4/(d-2)^2.

Derivatives are taken with autograd on a dense radial grid.
"""
from __future__ import annotations

import math

import torch

from .coefficients import Coefficients, radial_derivatives

D = 3


def _grid(c: Coefficients, n: int = 200_001) -> torch.Tensor:
    rmax = 1.05 * c.support_radius
    # geometric + linear mix: resolves both the inner scale ell and the bulk
    r_log = torch.logspace(math.log10(1e-4 * c.ell), math.log10(rmax), n // 2,
                           dtype=torch.float64)
    r_lin = torch.linspace(1e-4, rmax, n // 2, dtype=torch.float64)
    return torch.sort(torch.cat([r_log, r_lin])).values


def magnetic_sup(c: Coefficients, r: torch.Tensor | None = None) -> float:
    """sup a^2 r^2 |2 rho + r rho'|, so that beta = |eta| * magnetic_sup."""
    r = _grid(c) if r is None else r
    a = c.a(r)
    rho, rho1 = radial_derivatives(c.rho, r, 1)
    return float((a ** 2 * r ** 2 * (2 * rho + r * rho1).abs()).max())


def check_hypotheses(c: Coefficients, n: int = 200_001) -> dict:
    d = D
    r = _grid(c, n)
    a, a1, a2, a3 = radial_derivatives(c.a, r, 3)
    _, V1 = radial_derivatives(c.V, r, 1)

    lam_tan = 4 * a ** 2 - 2 * a * r * a1
    lam_rad = 4 * a ** 2 + 2 * a * r * a1
    kappa = float(torch.minimum(lam_tan, lam_rad).min().clamp(max=4.0))
    sigma = float((d * a + r * a1).min().clamp(max=float(d)))
    Lq = a * ((d ** 2 - 1) * a1 / r + (2 * d + 1) * a2 + r * a3) \
        + a1 * ((d + 1) * a1 + r * a2)
    mu = float((r ** 2 * (torch.relu(Lq) + 2 * torch.relu(a * r * V1))).max())
    beta = abs(c.eta) * magnetic_sup(c, r)
    eps_a = float((r * a1.abs() + r ** 2 * a2.abs() + r ** 3 * a3.abs()).max())
    CH = 4.0 / (d - 2) ** 2
    lhs = CH * mu + 4 * math.sqrt(CH) * beta
    rhs = kappa / 2
    return {
        "lambda": float(a.min()), "Lambda": float(a.max()),
        "M1": float(a.min()) > 0,
        "eps_a": eps_a, "kappa": kappa, "sigma": sigma,
        "M5": kappa > 0 and sigma > 0,
        "mu": mu, "beta": beta,
        "M6_lhs": lhs, "M6_rhs": rhs, "M6": lhs <= rhs and kappa > 0,
        "V_nonincreasing": bool((V1 <= 1e-12).all()),
        "all": (float(a.min()) > 0) and kappa > 0 and sigma > 0
               and lhs <= rhs and c.V0 >= 0,
    }


def max_admissible_K(base: Coefficients, eta_share: float = 0.25,
                     tol: float = 1e-4) -> float:
    """Largest K for which C_H mu <= (1 - eta_share) kappa/2 (eta = 0),
    leaving the fraction ``eta_share`` of the (M6) budget to the magnetic term."""
    def ok(K):
        c = Coefficients(**{**base.to_dict(), "K": K, "eta": 0.0})
        h = check_hypotheses(c, n=40_001)
        return h["kappa"] > 0 and 4.0 * h["mu"] <= (1 - eta_share) * h["kappa"] / 2
    lo, hi = 0.0, 1.0
    while ok(hi):
        lo, hi = hi, 2 * hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def max_admissible_eta(c: Coefficients, safety: float = 0.98) -> float:
    """Largest |eta| keeping (M6), for the metric of ``c``."""
    h = check_hypotheses(Coefficients(**{**c.to_dict(), "eta": 0.0}))
    room = h["M6_rhs"] - 4.0 * h["mu"]
    if room <= 0:
        return 0.0
    return safety * room / (8.0 * magnetic_sup(c))   # 4 sqrt(C_H) = 8
