"""Spherical collapse model for cosmological density fields.

Maps the linear density contrast delta_L to the nonlinear density rho
using the exact parametric solution for an Einstein-de Sitter universe.

References
----------
- Bernardeau F., 1994, ApJ, 433, 1
- Uhlemann C. et al., 2016, MNRAS, 460, 1529
"""

import numpy as np
from scipy.optimize import brentq
from typing import Union

ArrayLike = Union[float, np.ndarray]

# Critical linear overdensity for spherical collapse (EdS)
DELTA_C = 1.6865


def spherical_collapse(delta_L: ArrayLike) -> ArrayLike:
    """Map linear density contrast to nonlinear density.

    Uses the fitting formula: rho = (1 - delta_L / delta_c)^(-delta_c)
    which is accurate to ~1% for the exact parametric solution.

    Parameters
    ----------
    delta_L : float or array
        Linear density contrast(s).

    Returns
    -------
    float or array
        Nonlinear density rho = 1 + delta_NL.
        rho = 1 at delta_L = 0 (mean density).
        rho -> inf at delta_L -> delta_c (collapse).
        rho -> 0 at delta_L -> -inf (void).
    """
    delta_L = np.asarray(delta_L, dtype=float)
    rho = np.zeros_like(delta_L)

    mask_ok = (delta_L < DELTA_C) & (delta_L > -10)
    rho[mask_ok] = (1 - delta_L[mask_ok] / DELTA_C) ** (-DELTA_C)
    rho[delta_L >= DELTA_C] = 1e10
    rho[delta_L <= -10] = 1e-4

    return np.clip(rho, 1e-4, 1e10)


def inverse_spherical_collapse(rho: ArrayLike) -> ArrayLike:
    """Invert spherical collapse: given rho, find delta_L.

    delta_L = delta_c * (1 - rho^(-1/delta_c))

    Parameters
    ----------
    rho : float or array
        Nonlinear density (rho = 1 + delta).

    Returns
    -------
    float or array
        Linear density contrast delta_L.
    """
    rho = np.asarray(rho, dtype=float)
    rho_safe = np.clip(rho, 1e-4, 1e10)
    return DELTA_C * (1 - rho_safe ** (-1.0 / DELTA_C))


def spherical_collapse_exact(delta_L: float) -> float:
    """Exact parametric spherical collapse for a single value.

    Uses the parametric solution with theta (overdense) or
    eta (underdense) parameter.

    Parameters
    ----------
    delta_L : float
        Linear density contrast.

    Returns
    -------
    float
        Nonlinear density rho.
    """
    if delta_L >= DELTA_C:
        return 1e10
    if delta_L <= -5.0:
        return 1e-4

    if delta_L > 0:
        # Overdense: parametric with theta
        def eq(theta):
            if theta < 1e-10:
                return -delta_L
            return (
                (3.0 / 5.0)
                * (0.75) ** (2.0 / 3.0)
                * (theta - np.sin(theta)) ** (2.0 / 3.0)
                - delta_L
            )

        try:
            theta = brentq(eq, 1e-10, 2 * np.pi - 0.001)
            rho = (
                9.0
                * (theta - np.sin(theta)) ** 2
                / (2.0 * (1.0 - np.cos(theta)) ** 3)
            )
            return max(rho, 1e-4)
        except ValueError:
            return spherical_collapse(np.array([delta_L]))[0]
    else:
        # Underdense: hyperbolic parametric
        def eq(eta):
            if eta < 1e-10:
                return delta_L
            return (
                -(3.0 / 5.0)
                * (0.75) ** (2.0 / 3.0)
                * (np.sinh(eta) - eta) ** (2.0 / 3.0)
                - delta_L
            )

        try:
            eta = brentq(eq, 1e-10, 20)
            rho = (
                9.0
                * (np.sinh(eta) - eta) ** 2
                / (2.0 * (np.cosh(eta) - 1.0) ** 3)
            )
            return max(rho, 1e-4)
        except ValueError:
            return spherical_collapse(np.array([delta_L]))[0]
