"""Axisymmetric reduction of the magnetic operator and its discretization.

In cylindrical coordinates x = (s cos(th), s sin(th), z) the magnetic potential
is b = eta rho(r) s e_th. For u = f(s, z) e^{i m th} a direct computation gives

    grad_b u = ( d_s f,  i (m/s - eta rho s) f,  d_z f ) e^{i m th},

    H u = [ -(1/s) d_s(s a d_s f) - d_z(a d_z f)
            + a (m/s - eta rho(r) s)^2 f + V f ] e^{i m th},     r = sqrt(s^2+z^2),

so each angular mode m is invariant under the (linear and nonlinear) flow and
the 3D problem becomes a 2D problem in the meridian half-plane (s, z), s > 0,
with the weight 2 pi s ds dz. Note that the effective potential
a (m/s - eta rho s)^2 is NOT even in eta when m != 0: the sign of the field
relative to the angular momentum matters (a Zeeman-type term -2 m eta rho a).

Discretization: finite volumes on cell centres s_i = (i+1/2) h, z_j = -Z +
(j+1/2) h; fluxes at the faces. The flux through the axis s = 0 vanishes, and
homogeneous Dirichlet conditions are imposed on the outer box (the outgoing
waves are removed beforehand by an absorbing layer, see solver.py). The
discrete operator is symmetric and nonnegative with respect to the weighted
inner product  <f, g> = 2 pi h^2 sum_i s_i conj(f_i) g_i,  exactly as H is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .coefficients import Coefficients

DTYPE = torch.float64
CDTYPE = torch.complex128


@dataclass
class Grid:
    S: float      # radial extent of the box, s in (0, S)
    Z: float      # vertical extent, z in (-Z, Z)
    h: float      # mesh size

    def __post_init__(self):
        self.Ns = int(round(self.S / self.h))
        self.Nz = int(round(2 * self.Z / self.h))
        h = self.h
        self.s = (torch.arange(self.Ns, dtype=DTYPE) + 0.5) * h
        self.z = -self.Z + (torch.arange(self.Nz, dtype=DTYPE) + 0.5) * h
        self.SS, self.ZZ = torch.meshgrid(self.s, self.z, indexing="ij")
        self.R = torch.sqrt(self.SS ** 2 + self.ZZ ** 2)
        self.weight = 2 * math.pi * h * h * self.SS      # volume of each ring

    @property
    def shape(self):
        return (self.Ns, self.Nz)

    def integrate(self, g: torch.Tensor) -> float:
        return float((self.weight * g).sum())


class MagneticOperator:
    """Discrete H acting on the m-th angular mode."""

    def __init__(self, grid: Grid, coeffs: Coefficients, m: int = 0):
        self.grid, self.coeffs, self.m = grid, coeffs, m
        g, h = grid, grid.h
        # radial faces at s = (i+1) h  (face i separates cells i and i+1;
        # the last one is the outer wall s = S)
        sf = (torch.arange(g.Ns, dtype=DTYPE) + 1.0) * h
        SF, ZS = torch.meshgrid(sf, g.z, indexing="ij")
        self.coef_s = coeffs.a(torch.sqrt(SF ** 2 + ZS ** 2)) * SF / h ** 2
        # vertical faces at z = -Z + j h, j = 0..Nz
        zf = -g.Z + torch.arange(g.Nz + 1, dtype=DTYPE) * h
        SZ, ZF = torch.meshgrid(g.s, zf, indexing="ij")
        self.coef_z = coeffs.a(torch.sqrt(SZ ** 2 + ZF ** 2)) / h ** 2
        R = g.R
        self.a_c = coeffs.a(R)
        self.rho_c = coeffs.rho(R)
        self.W_mag = self.a_c * (m / g.SS - coeffs.eta * self.rho_c * g.SS) ** 2
        self.W = self.W_mag + coeffs.V(R)
        self._zrow = torch.zeros(1, g.Nz, dtype=CDTYPE)
        self._zcol = torch.zeros(g.Ns, 1, dtype=CDTYPE)

    def apply(self, f: torch.Tensor) -> torch.Tensor:
        """H f."""
        s = self.grid.SS
        fp = torch.cat([f, self._zrow], 0)
        flux = self.coef_s * (fp[1:] - fp[:-1])                    # (Ns, Nz)
        flux_m = torch.cat([self._zrow, flux[:-1]], 0)
        out = -(flux - flux_m) / s
        fz = torch.cat([self._zcol, f, self._zcol], 1)
        fluxz = self.coef_z * (fz[:, 1:] - fz[:, :-1])             # (Ns, Nz+1)
        out = out - (fluxz[:, 1:] - fluxz[:, :-1])
        return out + self.W * f

    __call__ = apply

    def spectral_bound(self) -> float:
        """Gershgorin upper bound for the spectrum (H >= 0 here)."""
        s = self.grid.SS
        cs_m = torch.cat([torch.zeros(1, self.grid.Nz, dtype=DTYPE),
                          self.coef_s[:-1]], 0)
        kin = (self.coef_s + cs_m) / s + self.coef_z[:, 1:] + self.coef_z[:, :-1]
        return float((2 * kin + self.W).max())

    # quadratic forms -------------------------------------------------------
    def inner(self, f, g) -> complex:
        return complex((self.grid.weight * f.conj() * g).sum())

    def quadratic(self, f) -> float:
        """<H f, f>  (real)."""
        return self.inner(f, self.apply(f)).real
