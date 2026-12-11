"""Run every experiment and store the results as .npz files.

    python scripts/run_all.py                 # everything (~1.5 h of CPU time; two groups can run in parallel)
    python scripts/run_all.py --only main     # one group
    python scripts/run_all.py --quick         # coarse smoke run (~2 min)

Groups: hypotheses, main, magnetic, amplitude, scattering, convergence.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nlsmag import Coefficients, check_hypotheses  # noqa: E402
from nlsmag import experiments as ex  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def group_hypotheses(out, q):
    rows = {}
    for name in ("theorem", "beyond"):
        c = ex.case(name)
        rows[name] = {"coefficients": c.to_dict(), "checks": check_hypotheses(c)}
    (out / "hypotheses.json").write_text(json.dumps(rows, indent=2))
    log("hypotheses written")


def group_main(out, q):
    h, T = (0.3, 6.0) if q else (0.15, 24.0)
    snaps = tuple(np.round(np.arange(0, T + 1e-9, 0.5), 6))
    for name in ("theorem", "beyond"):
        c = ex.case(name)
        for nonlinear in (True, False):
            tag = f"main_{name}_{'nl' if nonlinear else 'lin'}"
            r = ex.run_case(c, h=h, T=T, nonlinear=nonlinear, snap_times=snaps)
            ex.save_run(r, out / f"{tag}.npz", with_snapshots=True)
            log(f"{tag}: {r.wall_time:.0f}s, Chebyshev terms {r.n_terms}")


def group_magnetic(out, q):
    h, T = (0.3, 6.0) if q else (0.2, 24.0)
    for eta in (-0.5, 0.0, 0.5):
        c = Coefficients(**{**ex.case("beyond").to_dict(), "eta": eta})
        for m in (1, -1) if eta == 0.5 else (1,):
            r = ex.run_case(c, m=m, h=h, T=T, snap_times=(0.0, 1.0, 2.0, 4.0))
            ex.save_run(r, out / f"magnetic_eta{eta:+.1f}_m{m:+d}.npz", with_snapshots=True)
            log(f"magnetic eta={eta} m={m}: {r.wall_time:.0f}s")


def group_amplitude(out, q):
    h, T = (0.3, 6.0) if q else (0.2, 24.0)
    amps = (1.0, 4.0) if q else (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)
    for name in ("theorem", "beyond"):
        c = ex.case(name)
        r = ex.run_case(c, h=h, T=T, amplitude=1.0, nonlinear=False)
        ex.save_run(r, out / f"amp_{name}_linear.npz")
        for A in amps:
            r = ex.run_case(c, h=h, T=T, amplitude=A)
            ex.save_run(r, out / f"amp_{name}_A{A:.1f}.npz")
            log(f"amplitude {name} A={A}: {r.wall_time:.0f}s")


def group_scattering(out, q):
    h, T = (0.3, 6.0) if q else (0.2, 24.0)
    branches = (1.0, 2.0, 4.0) if q else (1.0, 2.0, 4.0, 8.0, 16.0)
    for name in ("theorem", "beyond"):
        nl, res = ex.scattering_test(ex.case(name), branches, T=T, h=h)
        ex.save_run(nl, out / f"scatter_{name}_nl.npz")
        np.savez_compressed(out / f"scatter_{name}_delta.npz",
                            **{f"T{tb:g}_t": v[0] for tb, v in res.items()},
                            **{f"T{tb:g}_d": v[1] for tb, v in res.items()})
        log(f"scattering {name} done")


def group_convergence(out, q):
    T = 3.0 if q else 8.0
    runs = [(0.3, 0.02), (0.2, 0.02)] if q else [(0.3, 0.02), (0.2, 0.02), (0.15, 0.02),
                                                  (0.1, 0.02), (0.15, 0.01)]
    for h, dt in runs:
        r = ex.run_case(ex.case("beyond"), h=h, dt=dt, T=T)
        ex.save_run(r, out / f"conv_h{h:.2f}_dt{dt:.3f}.npz")
        log(f"convergence h={h} dt={dt}: {r.wall_time:.0f}s")


GROUPS = {"hypotheses": group_hypotheses, "main": group_main,
          "magnetic": group_magnetic, "amplitude": group_amplitude,
          "scattering": group_scattering, "convergence": group_convergence}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--only", nargs="*", choices=list(GROUPS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.only or GROUPS:
        log(f"--- {name}")
        GROUPS[name](out, a.quick)


if __name__ == "__main__":
    main()
