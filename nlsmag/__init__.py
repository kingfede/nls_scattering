"""nlsmag: axisymmetric simulations of the defocusing magnetic NLS
    i u_t + grad_b.(A grad_b u) - V u = |u|^{alpha-1} u   in R^3
(Theorem 1.3 of D'Ancona-Ferri)."""
from .coefficients import Coefficients, smooth_step, radial_derivatives
from .hypotheses import check_hypotheses, max_admissible_K, max_admissible_eta, magnetic_sup
from .operator import Grid, MagneticOperator
from .solver import (ChebyshevPropagator, simulate, initial_datum, absorber,
                     strichartz_pair, RunResult)

__all__ = ["Coefficients", "smooth_step", "radial_derivatives", "check_hypotheses",
           "max_admissible_K", "max_admissible_eta", "magnetic_sup", "Grid",
           "MagneticOperator", "ChebyshevPropagator", "simulate", "initial_datum",
           "absorber", "strichartz_pair", "RunResult"]
