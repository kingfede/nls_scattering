"""Time integration of the defocusing NLS

    i d_t u - H u = |u|^{alpha-1} u

for one angular mode, by Strang splitting:

    u(t+dt) ~ N(dt/2) exp(-i dt H) N(dt/2) u(t),

where N(tau) f = exp(-i tau |f|^{alpha-1}) f is solved exactly (|f| is constant
along it) and the linear propagator exp(-i dt H) is applied by a Chebyshev
(Jacobi-Anger) expansion, which is unitary up to the truncation tolerance and
costs only matrix-vector products. Outgoing waves are removed by an absorbing
layer near the outer walls (multiplication by exp(-tau gamma) inside N); the
mass it removes is recorded, so that

    ||u(t)||^2_{L^2(box)} + absorbed(t) = ||u(0)||^2   (up to time-step error).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.special import jv

from .coefficients import radial_derivatives, smooth_step
from .operator import CDTYPE, DTYPE, MagneticOperator


class ChebyshevPropagator:
    """f -> exp(-i dt H) f."""

    def __init__(self, op: MagneticOperator, dt: float, tol: float = 1e-14):
        self.op = op
        self.lam = 1.02 * op.spectral_bound()
        self.half = self.lam / 2
        zeta = dt * self.half
        k = 0
        while not (k > zeta and abs(jv(k, zeta)) < tol and abs(jv(k + 1, zeta)) < tol):
            k += 1
        n = k + 1
        ks = np.arange(n)
        c = np.where(ks == 0, 1.0, 2.0) * (-1j) ** ks * jv(ks, zeta) * np.exp(-1j * zeta)
        self.c = [complex(x) for x in c]
        self.n_terms = n

    def _x(self, v):
        return (self.op.apply(v) - self.half * v) / self.half

    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        t_prev, t_cur = f, self._x(f)
        acc = self.c[0] * t_prev + self.c[1] * t_cur
        for k in range(2, self.n_terms):
            t_next = 2 * self._x(t_cur) - t_prev
            acc = acc + self.c[k] * t_next
            t_prev, t_cur = t_cur, t_next
        return acc


def absorber(grid, width: float, strength: float) -> torch.Tensor:
    """gamma(s, z) >= 0, zero in the interior, quadratic ramp in the layer."""
    ds = torch.relu(grid.SS - (grid.S - width))
    dz = torch.relu(grid.ZZ.abs() - (grid.Z - width))
    delta = torch.maximum(ds, dz) / width
    return strength * delta ** 2


def virial_multiplier(R: float):
    """m(x) = R^2 rho_v(|x|/R) with rho_v(t) = t^2/2 for t < 1, 0 for t > 2
    (the multiplier of Section 6 of the paper)."""
    def m(r):
        t = r / R
        return R ** 2 * 0.5 * t ** 2 * smooth_step(t, 1.0, 2.0)
    return m


@dataclass
class RunResult:
    t: np.ndarray
    mass: np.ndarray            # ||u||^2 in the box
    absorbed: np.ndarray        # mass removed by the absorbing layer
    local_mass: np.ndarray      # ||u||^2 on {|x| < R_loc}
    l4: np.ndarray              # ||u||_{L^4}
    linf: np.ndarray
    energy: np.ndarray          # 1/2 <Hu,u> + 1/(alpha+1) ||u||^{alpha+1}
    kinetic: np.ndarray         # <Hu,u>
    potential: np.ndarray       # ||u||_{L^{alpha+1}}^{alpha+1}
    theta: np.ndarray           # int m |u|^2
    dtheta: np.ndarray          # Theta'(t) (Theorem 6.2)
    t_fine: np.ndarray          # every step
    strichartz_cum: np.ndarray  # int_0^t ||u||_{L^q}^p, (p,q) = (8/3, 4) for alpha=3
    snapshots: dict = field(default_factory=dict)   # time -> complex64 array
    f_final: torch.Tensor | None = None
    wall_time: float = 0.0
    n_terms: int = 0
    params: dict = field(default_factory=dict)


def strichartz_pair(alpha: float, d: int = 3):
    q = alpha + 1
    p = 4 * (alpha + 1) / (d * (alpha - 1))
    return p, q


class Diagnostics:
    def __init__(self, op: MagneticOperator, alpha: float, R_loc: float, R_vir: float):
        self.op, self.alpha = op, alpha
        g = op.grid
        self.w = g.weight
        self.ball = (g.R < R_loc).to(DTYPE)
        mfun = virial_multiplier(R_vir)
        flatR = g.R.reshape(-1)
        m0, m1 = radial_derivatives(mfun, flatR, 1)
        self.m = m0.reshape(g.shape)
        # A grad m = a m'(r) x / r ;  <A grad m, grad_b u> = a m'/r (s d_s + z d_z) f
        self.coef_vir = op.a_c * (m1.reshape(g.shape) / g.R)

    def _grad(self, f):
        h = self.op.grid.h
        fs = torch.empty_like(f)
        fs[1:-1] = (f[2:] - f[:-2]) / (2 * h)
        fs[0] = (f[1] - f[0]) / h
        fs[-1] = -f[-2] / (2 * h)
        fz = torch.empty_like(f)
        fz[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2 * h)
        fz[:, 0] = f[:, 1] / (2 * h)
        fz[:, -1] = -f[:, -2] / (2 * h)
        return fs, fz

    def __call__(self, f) -> dict:
        g, w, a = self.op.grid, self.w, self.alpha
        rho = f.real ** 2 + f.imag ** 2
        fs, fz = self._grad(f)
        X = g.SS * fs + g.ZZ * fz
        dtheta = 2 * float((w * self.coef_vir * (X * f.conj()).imag).sum())
        kin = self.op.quadratic(f)
        pot = float((w * rho ** ((a + 1) / 2)).sum())
        return {
            "mass": float((w * rho).sum()),
            "local_mass": float((w * self.ball * rho).sum()),
            "l4": float((w * rho ** 2).sum()) ** 0.25,
            "linf": float(rho.max()) ** 0.5,
            "kinetic": kin, "potential": pot,
            "energy": 0.5 * kin + pot / (a + 1),
            "theta": float((w * self.m * rho).sum()),
            "dtheta": dtheta,
        }


def simulate(op: MagneticOperator, f0: torch.Tensor, T: float, dt: float, *,
             alpha: float = 3.0, nonlinear: bool = True,
             gamma: torch.Tensor | None = None, diag_every: int = 5,
             snap_times=(), R_loc: float = 8.0, R_vir: float = 8.0,
             verbose: bool = False) -> RunResult:
    prop = ChebyshevPropagator(op, dt)
    diag = Diagnostics(op, alpha, R_loc, R_vir)
    w = op.grid.weight
    p, q = strichartz_pair(alpha)
    f = f0.to(CDTYPE).clone()
    nsteps = int(round(T / dt))
    decay = torch.exp(-0.5 * dt * gamma) if gamma is not None else None
    snap_steps = {int(round(ts / dt)): ts for ts in snap_times}

    rec = {k: [] for k in ("t", "mass", "absorbed", "local_mass", "l4", "linf",
                           "energy", "kinetic", "potential", "theta", "dtheta")}
    t_fine, s_cum = [0.0], [0.0]
    absorbed, cum = 0.0, 0.0

    def lq_p(f):
        rho = f.real ** 2 + f.imag ** 2
        return float((w * rho ** (q / 2)).sum()) ** (p / q)

    def record(t, f):
        d = diag(f)
        rec["t"].append(t)
        rec["absorbed"].append(absorbed)
        for k, v in d.items():
            rec[k].append(v)

    def half_step(f):
        nonlocal absorbed
        if nonlinear:
            rho = f.real ** 2 + f.imag ** 2
            f = f * torch.exp(-0.5j * dt * rho ** ((alpha - 1) / 2))
        if decay is not None:
            before = float((w * (f.real ** 2 + f.imag ** 2)).sum())
            f = f * decay
            absorbed += before - float((w * (f.real ** 2 + f.imag ** 2)).sum())
        return f

    snaps = {}
    if 0 in snap_steps:
        snaps[snap_steps[0]] = f.numpy().astype(np.complex64)
    record(0.0, f)
    prev = lq_p(f)
    t0 = time.time()
    for n in range(1, nsteps + 1):
        f = half_step(f)
        f = prop(f)
        f = half_step(f)
        cur = lq_p(f)
        cum += 0.5 * dt * (prev + cur)          # trapezoid in time
        prev = cur
        t = n * dt
        t_fine.append(t)
        s_cum.append(cum)
        if n % diag_every == 0 or n == nsteps:
            record(t, f)
        if n in snap_steps:
            snaps[snap_steps[n]] = f.numpy().astype(np.complex64)
        if verbose and n % max(1, nsteps // 10) == 0:
            print(f"  t={t:7.2f}  mass={rec['mass'][-1]:.4e}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    out = {k: np.asarray(v) for k, v in rec.items()}
    return RunResult(**out, t_fine=np.asarray(t_fine), strichartz_cum=np.asarray(s_cum),
                     snapshots=snaps, f_final=f, wall_time=time.time() - t0,
                     n_terms=prop.n_terms,
                     params=dict(T=T, dt=dt, alpha=alpha, nonlinear=nonlinear,
                                 m=op.m, h=op.grid.h, S=op.grid.S, Z=op.grid.Z,
                                 p=p, q=q, **op.coeffs.to_dict()))


def initial_datum(grid, m: int, amplitude: float, width: float = 1.5,
                  z0: float = 0.0, k0: float = 0.0, s0: float = 0.0) -> torch.Tensor:
    """f(s, z) = A (s/w)^{|m|} exp(-((s-s0)^2 + (z-z0)^2)/(2w^2)) e^{i k0 z}:
    a ring (|m| >= 1) or a ball (m = 0) centred at (s0, z0), with momentum k0
    along the x3-axis. Smooth in R^3 when s0 = 0."""
    S, Z = grid.SS, grid.ZZ
    env = torch.exp(-((S - s0) ** 2 + (Z - z0) ** 2) / (2 * width ** 2))
    f = amplitude * (S / width) ** abs(m) * env * torch.exp(1j * k0 * Z)
    return f.to(CDTYPE)
