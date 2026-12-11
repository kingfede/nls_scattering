"""Make every figure from the .npz files written by run_all.py.

    python scripts/make_figures.py [--data data] [--out figures] [--no-gif]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nlsmag import Coefficients  # noqa: E402
from nlsmag import experiments as ex  # noqa: E402
from nlsmag import plotting as pl  # noqa: E402


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def build(data: Path, out: Path, gif: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    figs = {}
    cases = {n: ex.case(n) for n in ("theorem", "beyond")}
    hyp = {n: v["checks"] for n, v in json.loads((data / "hypotheses.json").read_text()).items()}

    figs["coefficients"] = pl.fig_coefficients(cases, hyp)

    main = {(n, k): ex.load_run(data / f"main_{n}_{k}.npz")
            for n in cases for k in ("nl", "lin")}
    avail = main[("theorem", "nl")].snapshots
    times = [t for t in (0.0, 1.0, 2.0, 4.0, 8.0) if t in avail]
    rows = [("nonlinear", pl.COL["theorem"], main[("theorem", "nl")]),
            ("linear flow", pl.GREY, main[("theorem", "lin")])]
    figs["snapshots"] = pl.fig_snapshots(rows, times, cases["theorem"].metric_support)
    figs["diagnostics"] = pl.fig_diagnostics(main)

    mag = {}
    for p in sorted(data.glob("magnetic_eta*_m*.npz")):
        stem = p.stem.split("_")
        mag[(float(stem[1][3:]), int(stem[2][1:]))] = ex.load_run(p)
    figs["magnetic"] = pl.fig_magnetic(mag)

    amp, lin = {}, {}
    for n in cases:
        lin[n] = ex.load_run(data / f"amp_{n}_linear.npz")
        lst = [(float(p.stem.split("_A")[1]), ex.load_run(p))
               for p in data.glob(f"amp_{n}_A*.npz")]
        amp[n] = sorted(lst, key=lambda x: x[0])
    figs["amplitude"] = pl.fig_amplitude(amp, lin)

    delta = {}
    for n in cases:
        z = np.load(data / f"scatter_{n}_delta.npz")
        tbs = sorted({float(k[1:].split("_")[0]) for k in z.files})
        delta[n] = {tb: (z[f"T{tb:g}_t"], z[f"T{tb:g}_d"]) for tb in tbs}
    figs["scattering"] = pl.fig_scattering(delta)

    conv = {}
    for p in data.glob("conv_h*_dt*.npz"):
        h = float(p.stem.split("_h")[1].split("_")[0])
        dt = float(p.stem.split("_dt")[1])
        conv[(h, dt)] = ex.load_run(p)
    figs["convergence"] = pl.fig_convergence(conv)

    if gif:
        pl.make_gif([("nonlinear (A₀ = 4)", pl.COL["theorem"], main[("theorem", "nl")]),
                     ("linear flow, same datum", pl.GREY, main[("theorem", "lin")])],
                    out / "evolution.gif")
    return figs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    figs = build(Path(a.data), Path(a.out), gif=not a.no_gif)
    for name, fig in figs.items():
        save(fig, Path(a.out) / f"{name}.png")


if __name__ == "__main__":
    main()
