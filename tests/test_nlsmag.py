"""Consistency tests: run with `pytest -q` from the repository root."""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nlsmag import (Coefficients, Grid, MagneticOperator, ChebyshevPropagator,  # noqa: E402
                    simulate, initial_datum, check_hypotheses, radial_derivatives)

COEF = Coefficients(K=1.0, L=3.0, ell=0.1, eta=0.4, V0=2.0)


def dense(op):
    g = op.grid
    n = g.Ns * g.Nz
    eye = torch.eye(n, dtype=torch.complex128).reshape(n, g.Ns, g.Nz)
    return torch.stack([op.apply(eye[k]).reshape(-1) for k in range(n)], 1)


@pytest.mark.parametrize("m", [0, 1, 2])
def test_operator_symmetric_nonnegative(m):
    g = Grid(S=3.0, Z=3.0, h=0.25)
    op = MagneticOperator(g, COEF, m)
    H = dense(op)
    W = g.weight.reshape(-1).to(torch.complex128)
    M = W[:, None] * H
    assert (M - M.conj().T).abs().max() < 1e-12 * M.abs().max()
    d = g.weight.reshape(-1).sqrt()
    Hs = d[:, None] * H.real / d[None, :]
    lam = torch.linalg.eigvalsh(0.5 * (Hs + Hs.T))
    assert lam.min() > 0
    assert lam.max() <= op.spectral_bound()


def test_chebyshev_matches_exact_exponential():
    g = Grid(S=3.0, Z=3.0, h=0.25)
    op = MagneticOperator(g, COEF, 1)
    d = g.weight.reshape(-1).sqrt()
    Hs = d[:, None] * dense(op).real / d[None, :]
    w, V = torch.linalg.eigh(0.5 * (Hs + Hs.T))
    dt = 0.07
    U = (V * torch.exp(-1j * dt * w.to(torch.complex128))) @ V.T.to(torch.complex128)
    f = initial_datum(g, 1, 1.0, width=1.0)
    exact = (U @ (d * f.reshape(-1))) / d
    approx = ChebyshevPropagator(op, dt)(f).reshape(-1)
    assert (approx - exact).abs().max() < 1e-12 * exact.abs().max()


def test_free_operator_converges_to_laplacian():
    """Without coefficients, H f -> -Laplace f for a smooth m = 1 mode."""
    c = Coefficients(K=0.0, V0=0.0, eta=0.0)
    errs = []
    for h in (0.2, 0.1):
        g = Grid(S=8.0, Z=8.0, h=h)
        op = MagneticOperator(g, c, 1)
        s, z = g.SS, g.ZZ
        f = (s * torch.exp(-(s ** 2 + z ** 2) / 2)).to(torch.complex128)
        # u = x1 e^{-|x|^2/2} = s cos(th) e^{-r^2/2}; -Lap u = (5 - r^2) u
        exact = (5 - (s ** 2 + z ** 2)) * f
        mask = ((s ** 2 + z ** 2) < 16).to(torch.float64)
        e = (op.apply(f) - exact).abs()
        # weighted L^2 (the norm of the flow); the cells touching the axis carry
        # an O(h) consistency error but a vanishing weight
        errs.append(float((g.weight * mask * e ** 2).sum()) ** 0.5)
    assert errs[1] < errs[0] / 3          # ~ second order


def test_conservation_without_absorber():
    g = Grid(S=12.0, Z=12.0, h=0.2)
    op = MagneticOperator(g, COEF, 1)
    f0 = initial_datum(g, 1, 1.5, width=1.0)
    r = simulate(op, f0, T=0.5, dt=0.005, diag_every=20)
    assert abs(r.mass[-1] / r.mass[0] - 1) < 1e-10
    assert abs(r.energy[-1] / r.energy[0] - 1) < 1e-3


def test_Q_eigenvalues_against_autograd():
    """Q of (M5), computed from A(x) = a(|x|) I by 3D autograd, has the
    eigenvalues 4a^2 -+ 2 a r a' used in hypotheses.py."""
    c = Coefficients(K=1.0, L=3.0, ell=0.3)
    torch.manual_seed(0)
    for _ in range(5):
        x = (torch.randn(3, dtype=torch.float64) * 2).requires_grad_(True)
        a = c.a(torch.linalg.norm(x))
        (ga,) = torch.autograd.grad(a, x)
        A = a.detach() * torch.eye(3, dtype=torch.float64)
        dA = torch.einsum("i,jl->ijl", ga, torch.eye(3, dtype=torch.float64))  # d_i A_jl
        xv = x.detach()
        Q = 2 * (torch.einsum("ik,l,ijl->jk", A, xv, dA) + torch.einsum("ij,l,ikl->jk", A, xv, dA)) \
            + 4 * A @ A - 2 * torch.einsum("il,l,ijk->jk", A, xv, dA)
        ev = torch.linalg.eigvalsh(0.5 * (Q + Q.T))
        r = torch.linalg.norm(xv)
        _, a1 = radial_derivatives(c.a, r.reshape(1), 1)
        av, a1 = float(a), float(a1)
        expect = sorted([4 * av ** 2 + 2 * av * float(r) * a1] + [4 * av ** 2 - 2 * av * float(r) * a1] * 2)
        assert np.allclose(sorted(ev.tolist()), expect, atol=1e-10)


def test_Lq_formula_against_autograd():
    """L q = div(a grad q) with q = d a + r a', checked by 3D autograd."""
    c = Coefficients(K=1.0, L=3.0, ell=0.3)
    d = 3
    x =torch.tensor([[0.7, -0.4, 1.1], [2.0, 1.0, -0.5]], dtype=torch.float64)
    for xi in x:
        xi = xi.clone().requires_grad_(True)
        r = torch.linalg.norm(xi)
        a = c.a(r)
        (ga,) = torch.autograd.grad(a, xi, create_graph=True)
        q = d * a + (ga * xi).sum()          # q = div(A x) = d a + r a'
        (gq,) = torch.autograd.grad(q, xi, create_graph=True)
        flux = c.a(torch.linalg.norm(xi)) * gq
        Lq = sum(torch.autograd.grad(flux[k], xi, retain_graph=True)[0][k] for k in range(3))
        rv = torch.linalg.norm(xi.detach()).reshape(1)
        a0, a1, a2, a3 = (float(v) for v in radial_derivatives(c.a, rv, 3))
        rr = float(rv)
        formula = a0 * ((d ** 2 - 1) * a1 / rr + (2 * d + 1) * a2 + rr * a3) + a1 * ((d + 1) * a1 + rr * a2)
        assert abs(float(Lq) - formula) < 1e-8 * (1 + abs(formula))


def test_theorem_case_satisfies_hypotheses():
    from nlsmag.hypotheses import max_admissible_eta
    c = Coefficients(K=0.5, L=6.0, ell=0.02, V0=5.0)
    c.eta = max_admissible_eta(c)
    assert check_hypotheses(c)["all"]
