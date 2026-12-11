"""Ready-made experiments (used by scripts/run_all.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .coefficients import Coefficients
from .hypotheses import max_admissible_eta
from .operator import Grid, MagneticOperator, CDTYPE
from .solver import simulate, initial_datum, absorber, RunResult

BOX = dict(S=36.0, Z=36.0)                 # computational box (s, |z| < 36)
ABSORBER = dict(width=12.0, strength=6.0)  # removes outgoing waves for r > 24
R_LOC = 8.0                                # ball where "local mass" is measured
                                           # (contains all the coefficients)


def case(name: str) -> Coefficients:
    """'theorem': satisfies (M1)-(M6) (checked numerically), ||A-I|| = 0.5,
                  largest admissible magnetic field;
       'beyond':  ||A-I|| = 2, eta = 0.5: (M5) holds but (M6) fails."""
    if name == "theorem":
        c = Coefficients(K=0.5, L=6.0, ell=0.02, V0=5.0, ell_V=3.0, ell_b=4.0)
        c.eta = max_admissible_eta(c)
        return c
    if name == "beyond":
        return Coefficients(K=2.0, L=6.0, ell=0.02, V0=5.0, ell_V=3.0, ell_b=4.0, eta=0.5)
    raise ValueError(name)


def make_problem(coeffs: Coefficients, m: int = 1, h: float = 0.15):
    g = Grid(h=h, **BOX)
    op = MagneticOperator(g, coeffs, m)
    gam = absorber(g, **ABSORBER)
    return g, op, gam


def run_case(coeffs: Coefficients, *, m: int = 1, amplitude: float = 4.0,
             width: float = 1.5, h: float = 0.15, T: float = 24.0, dt: float = 0.02,
             nonlinear: bool = True, snap_times=(), f0=None, verbose=False,
             diag_every: int | None = None) -> RunResult:
    g, op, gam = make_problem(coeffs, m, h)
    if f0 is None:
        f0 = initial_datum(g, m, amplitude, width=width)
    de = diag_every or max(1, int(round(0.1 / dt)))
    res = simulate(op, f0, T, dt, nonlinear=nonlinear, gamma=gam, diag_every=de,
                   snap_times=snap_times, R_loc=R_LOC, R_vir=R_LOC, verbose=verbose)
    res.params.update(amplitude=amplitude, width=width)
    return res


def scattering_test(coeffs: Coefficients, branch_times, *, T: float = 24.0,
                    every: float = 0.5, **kw):
    """delta(T_b, t) = ||u(t) - exp(-i(t-T_b)H) u(T_b)||_{L^2} / ||u(0)||_{L^2}
    for t >= T_b: the distance between the nonlinear solution and the free
    (linear) evolution of its state at time T_b. Scattering means
    sup_t delta(T_b, t) -> 0 as T_b -> infinity."""
    dt = kw.get("dt", 0.02)
    times = np.round(np.arange(0, T + 1e-9, every), 6)
    nl = run_case(coeffs, T=T, snap_times=tuple(times), **kw)
    g, op, gam = make_problem(coeffs, kw.get("m", 1), kw.get("h", 0.15))
    norm0 = float(np.sqrt(nl.mass[0]))
    w = g.weight.numpy()
    out = {}
    for tb in branch_times:
        f_b = torch.from_numpy(nl.snapshots[float(tb)]).to(CDTYPE)
        lin_times = tuple(round(float(t - tb), 6) for t in times if t >= tb)
        lin = simulate(op, f_b, T - tb, dt, nonlinear=False, gamma=gam,
                       diag_every=10 ** 9, snap_times=lin_times)
        ts, ds = [], []
        for t in times:
            if t < tb:
                continue
            diff = nl.snapshots[float(t)] - lin.snapshots[round(t - tb, 6)]
            ts.append(t)
            ds.append(float(np.sqrt((w * np.abs(diff) ** 2).sum())) / norm0)
        out[float(tb)] = (np.asarray(ts), np.asarray(ds))
    nl.snapshots = {}          # free memory
    return nl, out


# --------------------------------------------------------------------- I/O
_FIELDS = ("t", "mass", "absorbed", "local_mass", "l4", "linf", "energy", "kinetic",
           "potential", "theta", "dtheta", "t_fine", "strichartz_cum")


def save_run(res: RunResult, path, with_snapshots: bool = False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {k: getattr(res, k) for k in _FIELDS}
    data["params"] = np.asarray(json.dumps(res.params))
    if with_snapshots and res.snapshots:
        ts = sorted(res.snapshots)
        data["snap_t"] = np.asarray(ts)
        data["snap_f"] = np.stack([res.snapshots[t] for t in ts])
    np.savez_compressed(path, **data)


def load_run(path) -> RunResult:
    z = np.load(path, allow_pickle=False)
    kw = {k: z[k] for k in _FIELDS}
    snaps = {}
    if "snap_t" in z:
        snaps = {float(t): f for t, f in zip(z["snap_t"], z["snap_f"])}
    return RunResult(**kw, snapshots=snaps, params=json.loads(str(z["params"])))
