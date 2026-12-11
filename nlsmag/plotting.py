"""Figures (plain matplotlib)."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import torch  # noqa: E402

from .coefficients import Coefficients, radial_derivatives  # noqa: E402

# colour-blind safe pair (blue / orange) + greys
COL = {"theorem": "#2166ac", "beyond": "#e08214"}
LABEL = {"theorem": "within (M1)–(M6)", "beyond": "beyond (M6)"}
GREY = "#555555"
PAGE_W = 7.2   # inches, full page / README width


def setup_style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 200, "savefig.bbox": "tight", "figure.dpi": 100,
        "mathtext.fontset": "dejavusans",
    })


def panel_letter(ax, letter, dx=-0.16, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------- helpers
def meridian_image(f, S, Z, h, crop=24.0):
    """|f|^2 on the meridian plane x2 = 0 (x1 = +-s), cropped to |x1|,|z| < crop.
    Returns (image[z, x1], extent)."""
    rho = np.abs(f) ** 2                         # (Ns, Nz)
    ns = int(round(crop / h))
    nz0 = int(round((Z - crop) / h))
    nz1 = int(round((Z + crop) / h))
    half = rho[:ns, nz0:nz1]                     # s in (0, crop)
    img = np.concatenate([half[::-1], half], 0).T  # rows: z, cols: x1 from -crop
    return img, (-crop, crop, -crop, crop)


def strichartz_norm(run):
    p = run.params["p"]
    return run.strichartz_cum ** (1.0 / p)


# ---------------------------------------------------------------- figures
def fig_coefficients(cases: dict, hyp: dict):
    setup_style()
    fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.3), gridspec_kw=dict(wspace=0.6))
    r = torch.logspace(-3, np.log10(12), 1500, dtype=torch.float64)
    rn = r.numpy()
    for name, c in cases.items():
        av = c.a(r).numpy()
        axs[0].plot(rn, av, color=COL[name], lw=1.6)
        axs[0].text(1.3e-3, av[0] + 0.07, LABEL[name], color=COL[name], fontsize=8,
                    va="bottom")
    axs[0].set_ylim(0.9, 3.4)
    for name, c in cases.items():
        rl = torch.linspace(0, 4.5, 1500, dtype=torch.float64)
        rho, rho1 = radial_derivatives(c.rho, rl, 1)
        B = np.abs(c.eta * (2 * rho + rl * rho1).numpy())
        axs[1].plot(rl.numpy(), np.where(B > 1e-5, B, np.nan), color=COL[name], lw=1.6)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("radius |x|")
    axs[0].set_ylabel("metric coefficient a(r)")
    axs[0].set_title("Metric A = a(|x|) I")
    axs[1].set_yscale("log")
    axs[1].set_ylim(1e-4, 3)
    axs[1].set_xlabel("radius |x|")
    axs[1].set_ylabel("field  |η (2ρ + rρ′)|")
    axs[1].set_title("Magnetic field")
    axs[1].set_xlim(0, 4.5)
    # (M6) budget
    names = list(cases)
    for i, name in enumerate(names):
        hh = hyp[name]
        ratio = hh["M6_lhs"] / hh["M6_rhs"]
        axs[2].plot([ratio], [i], "o", color=COL[name], ms=7)
        axs[2].annotate(f"{ratio:.3g}", (ratio, i), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8)
    axs[2].axvline(1.0, color=GREY, lw=1, ls="--")
    axs[2].text(1.08, len(names) - 0.55, "(M6) holds\nleft of line", fontsize=8,
                color=GREY, va="top")
    axs[2].set_xscale("log")
    axs[2].set_yticks(range(len(names)), [LABEL[n] for n in names])
    axs[2].set_ylim(-0.6, len(names) - 0.2)
    axs[2].set_xlim(0.3, 300)
    axs[2].set_xlabel("(C_H μ + 4√C_H β) / (κ/2)")
    axs[2].set_title("Smallness condition (M6)")
    for ax, l in zip(axs, "abc"):
        panel_letter(ax, l, dx=-0.62 if l == "c" else -0.25)
    return fig


def fig_snapshots(rows, times, support_radius, crop=24.0, decades=5.0):
    """rows: list of (label, colour, RunResult)."""
    setup_style()
    n = len(times)
    fig, axs = plt.subplots(len(rows), n, figsize=(PAGE_W, 1.55 * len(rows) + 0.5),
                            gridspec_kw=dict(wspace=0.06, hspace=0.12), squeeze=False)
    vmax = max(np.log10(np.abs(r.snapshots[float(times[0])]).max() ** 2) for _, _, r in rows)
    vmin = vmax - decades
    th = np.linspace(0, 2 * np.pi, 200)
    for i, (label, colour, r) in enumerate(rows):
        P = r.params
        for j, t in enumerate(times):
            ax = axs[i, j]
            img, ext = meridian_image(r.snapshots[float(t)], P["S"], P["Z"], P["h"], crop)
            im = ax.imshow(np.log10(np.maximum(img, 1e-30)), origin="lower", extent=ext,
                           cmap="magma", vmin=vmin, vmax=vmax, interpolation="bilinear")
            R = support_radius
            ax.plot(R * np.cos(th), R * np.sin(th), color="white", lw=0.6, ls=":")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(f"t = {t:g}", loc="center")
        axs[i, 0].set_ylabel(label, color=colour)
    cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.015, aspect=25)
    cb.set_label("log₁₀ |u|²")
    axs[-1, 0].plot([-crop + 2, -crop + 12], [-crop + 2.5] * 2, color="white", lw=1.5)
    axs[-1, 0].text(-crop + 7, -crop + 4, "10", color="white", ha="center", fontsize=7)
    return fig


def fig_diagnostics(main: dict):
    """main[(case, 'nl'|'lin')] -> RunResult"""
    setup_style()
    fig, axs = plt.subplots(2, 2, figsize=(PAGE_W, 4.6),
                            gridspec_kw=dict(wspace=0.42, hspace=0.5))
    ax = axs.ravel()
    for (name, kind), r in main.items():
        ls = "-" if kind == "nl" else "--"
        lw = 1.6 if kind == "nl" else 1.1
        col = COL[name]
        ax[0].semilogy(r.t, r.local_mass / r.mass[0], ls, color=col, lw=lw)
        ax[1].plot(r.t_fine, strichartz_norm(r) / np.sqrt(r.mass[0]), ls, color=col, lw=lw)
        ok = r.t > 0
        ax[2].loglog(r.t[ok], r.linf[ok] / r.linf[0], ls, color=col, lw=lw)
        ax[3].plot(r.t, r.dtheta / r.mass[0], ls, color=col, lw=lw)
    tt = np.array([3.0, 24.0])
    ax[2].loglog(tt, 2.0 * tt ** -1.5, color=GREY, lw=0.8)
    ax[2].text(9, 2.0 * 9 ** -1.5 * 1.6, "∝ t^(−3/2)", color=GREY, fontsize=8)
    ax[0].set_ylabel("mass in |x| < 8 (fraction)")
    ax[0].set_title("Local mass leaves the coefficients' region")
    ax[1].set_ylabel("Strichartz norm on [0, t] / ‖u₀‖₂")
    ax[1].set_title("Strichartz norm saturates (p = 8/3)")
    ax[2].set_ylabel("‖u(t)‖∞ / ‖u₀‖∞")
    ax[2].set_title("Dispersive decay")
    ax[3].set_ylabel("Θ′(t) / ‖u₀‖₂²")
    ax[3].set_title("Virial derivative stays bounded")
    ax[3].axhline(0, color=GREY, lw=0.6)
    for a_ in ax:
        a_.set_xlabel("time t")
    ax[0].set_ylim(2e-5, 2)
    handles = [Line2D([], [], color=COL[n], lw=1.6, label=LABEL[n]) for n in COL] + \
        [Line2D([], [], color="k", lw=1.6, label="nonlinear"),
         Line2D([], [], color="k", lw=1.1, ls="--", label="linear (same data)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
    for a_, l in zip(ax, "abcd"):
        panel_letter(a_, l, dx=-0.3)
    return fig


def fig_magnetic(runs: dict, t_img=1.0, crop=16.0):
    """runs[(eta, m)] -> RunResult (beyond geometry)."""
    setup_style()
    fig = plt.figure(figsize=(PAGE_W, 2.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[2.3, 1.35], wspace=0.7)
    left = outer[0, 0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.07], wspace=0.06)
    etas = (-0.5, 0.0, 0.5)
    cols = {-0.5: "#7b3294", 0.0: "#555555", 0.5: "#008837"}
    imgs = []
    for eta in etas:
        r = runs[(eta, 1)]
        img, ext = meridian_image(r.snapshots[float(t_img)], r.params["S"], r.params["Z"],
                                  r.params["h"], crop)
        imgs.append((img, ext))
    vmax = max(np.log10(i.max()) for i, _ in imgs)
    for k, (eta, (img, ext)) in enumerate(zip(etas, imgs)):
        ax = fig.add_subplot(left[0, k])
        im = ax.imshow(np.log10(np.maximum(img, 1e-30)), origin="lower", extent=ext,
                       cmap="magma", vmin=vmax - 4, vmax=vmax, interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(cols[eta])
            sp.set_linewidth(2)
            sp.set_visible(True)
        ax.set_title(f"η = {eta:+.1f}", loc="center", color=cols[eta])
        if k == 0:
            panel_letter(ax, "a", dx=-0.1)
            ax.text(0.04, 0.04, f"t = {t_img:g}, m = +1", transform=ax.transAxes,
                    color="white", fontsize=7)
    cax = fig.add_subplot(left[0, 3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("log₁₀ |u|²")
    ax = fig.add_subplot(outer[0, 1])
    for eta in etas:
        r = runs[(eta, 1)]
        ax.semilogy(r.t, r.local_mass / r.mass[0], color=cols[eta], lw=1.5,
                    label=f"η = {eta:+.1f}, m = +1")
    if (0.5, -1) in runs:
        r = runs[(0.5, -1)]
        ax.semilogy(r.t, r.local_mass / r.mass[0], color=cols[-0.5], lw=0, marker="o",
                    ms=2.5, markevery=10, label="η = +0.5, m = −1")
    ax.set_xlabel("time t")
    ax.set_ylabel("mass in |x| < 8 (fraction)")
    ax.set_title("Field orientation matters")
    ax.set_ylim(1e-5, 3)
    ax.legend(loc="upper right", fontsize=7)
    panel_letter(ax, "b", dx=-0.38)
    return fig


def fig_amplitude(amp: dict, lin: dict):
    """amp[case] -> list of (A, RunResult);  lin[case] -> linear run with A = 1."""
    setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.5), gridspec_kw=dict(wspace=0.35))
    for name, lst in amp.items():
        A = np.array([a for a, _ in lst])
        S = np.array([strichartz_norm(r)[-1] for _, r in lst]) / A
        axs[0].plot(A, S, "o-", color=COL[name], lw=1.4, ms=4, label=LABEL[name])
        axs[0].axhline(strichartz_norm(lin[name])[-1], color=COL[name], lw=1, ls="--")
        t99 = []
        for _, r in lst:
            frac = r.local_mass / r.mass[0]
            idx = np.nonzero(frac < 1e-2)[0]
            t99.append(r.t[idx[0]] if len(idx) else np.nan)
        axs[1].plot(A, t99, "o-", color=COL[name], lw=1.4, ms=4)
        fr = lin[name].local_mass / lin[name].mass[0]
        idx = np.nonzero(fr < 1e-2)[0]
        if len(idx):
            axs[1].axhline(lin[name].t[idx[0]], color=COL[name], lw=1, ls="--")
    axs[0].set_xlabel("amplitude of the datum, A")
    axs[0].set_ylabel("Strichartz norm on [0, 24] / A")
    axs[0].set_title("Global Strichartz norm stays finite")
    axs[0].legend(loc="lower left")
    axs[0].text(0.98, 0.80, "dashed: linear flow", transform=axs[0].transAxes,
                ha="right", va="top", fontsize=7, color=GREY)
    axs[1].set_xlabel("amplitude of the datum, A")
    axs[1].set_ylabel("time for 99 % of mass\nto leave |x| < 8")
    axs[1].set_title("Defocusing speeds up the exit")
    panel_letter(axs[0], "a", dx=-0.22)
    panel_letter(axs[1], "b", dx=-0.22)
    return fig


def fig_scattering(delta: dict):
    """delta[case] -> {T_b: (t, d)}"""
    setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.6), gridspec_kw=dict(wspace=0.42))
    name0 = "theorem"
    cmap = plt.get_cmap("Blues")
    tbs = sorted(delta[name0])
    for k, tb in enumerate(tbs):
        t, d = delta[name0][tb]
        t, d = t[1:], d[1:]                      # d = 0 at t = T
        axs[0].plot(t, d, color=cmap(0.35 + 0.65 * k / max(1, len(tbs) - 1)), lw=1.3)
        axs[0].text(t[-1] + 0.3, d[-1], f"{tb:g}", fontsize=7, va="center",
                    color=cmap(0.35 + 0.65 * k / max(1, len(tbs) - 1)))
    axs[0].set_yscale("log")
    axs[0].set_xlabel("time t")
    axs[0].set_ylabel("‖u(t) − free flow of u(T)‖₂ / ‖u₀‖₂")
    axs[0].set_title("Nonlinear vs free flow from time T")
    axs[0].text(0.03, 0.03, f"{LABEL[name0]}; labels: T", transform=axs[0].transAxes,
                ha="left", va="bottom", fontsize=7, color=GREY)
    for name, dd in delta.items():
        tb = np.array(sorted(dd))
        sup = np.array([dd[x][1].max() for x in tb])
        axs[1].loglog(tb, sup, "o-", color=COL[name], lw=1.4, ms=4, label=LABEL[name])
    axs[1].set_xlabel("branching time T")
    axs[1].set_ylabel("sup over t ≥ T")
    axs[1].set_title("Distance to a free solution → 0")
    axs[1].legend(loc="lower left")
    panel_letter(axs[0], "a", dx=-0.22)
    panel_letter(axs[1], "b", dx=-0.22)
    return fig


def fig_convergence(conv: dict):
    """conv[(h, dt)] -> RunResult (same datum, beyond geometry)."""
    setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.5), gridspec_kw=dict(wspace=0.35))
    keys = sorted(conv, key=lambda k: (-k[0], -k[1]))
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(keys):
        r = conv[k]
        axs[0].semilogy(r.t, r.local_mass / r.mass[0], color=cmap(i / max(1, len(keys) - 1)),
                        lw=1.3, label=f"h = {k[0]:g}, dt = {k[1]:g}")
    axs[0].set_xlabel("time t")
    axs[0].set_ylabel("mass in |x| < 8 (fraction)")
    axs[0].set_title("Local mass under refinement")
    axs[0].legend(loc="upper right", fontsize=7)
    hs = np.array(sorted({k[0] for k in keys if k[1] == 0.02}))
    vals = np.array([strichartz_norm(conv[(h, 0.02)])[-1] for h in hs])
    # Richardson extrapolation from the two finest grids, assuming order 2;
    # the coarser grids then test that assumption
    s_inf = vals[0] + (vals[0] - vals[1]) / ((hs[1] / hs[0]) ** 2 - 1)
    err = np.abs(vals - s_inf)
    axs[1].loglog(hs, err, "o", color=GREY, ms=5, zorder=3)
    hh = np.array([hs.min() * 0.9, hs.max() * 1.1])
    c2 = err[0] / hs[0] ** 2
    axs[1].loglog(hh, c2 * hh ** 2, color=COL["theorem"], lw=0.9, ls="--")
    axs[1].text(0.2, c2 * 0.2 ** 2 * 1.35, "∝ h²", color=COL["theorem"], fontsize=8,
                ha="right")
    axs[1].set_xlabel("mesh size h")
    axs[1].set_ylabel("|S(h) − S∞|  (S∞: Richardson)")
    T = conv[keys[0]].t[-1]
    axs[1].set_title(f"Strichartz norm S on [0, {T:g}]: error")
    panel_letter(axs[0], "a", dx=-0.22)
    panel_letter(axs[1], "b", dx=-0.22)
    return fig


def make_gif(rows, path, crop=24.0, decades=5.0, fps=8, dpi=120):
    """rows: list of (label, colour, RunResult with snapshots)."""
    from PIL import Image
    setup_style()
    times = sorted(rows[0][2].snapshots)
    vmax = max(np.log10(np.abs(r.snapshots[times[0]]).max() ** 2) for _, _, r in rows)
    frames = []
    for t in times:
        fig, axs = plt.subplots(1, len(rows), figsize=(3.0 * len(rows), 3.3), dpi=dpi)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.84, wspace=0.05)
        for ax, (label, colour, r) in zip(np.atleast_1d(axs), rows):
            P = r.params
            img, ext = meridian_image(r.snapshots[t], P["S"], P["Z"], P["h"], crop)
            ax.imshow(np.log10(np.maximum(img, 1e-30)), origin="lower", extent=ext,
                      cmap="magma", vmin=vmax - decades, vmax=vmax, interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(label, loc="center", color=colour)
        fig.suptitle(f"log₁₀|u|² in the plane x₂ = 0,  t = {t:5.1f}", y=0.98)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(buf.copy()))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=int(1000 / fps), loop=0, optimize=True)
    return path
