"""LDP prediction for the cosmological density PDF.

Uses the contraction principle with spherical collapse to predict
the one-point PDF of the nonlinear matter density field from first
principles, without simulations.

References
----------
- Bernardeau F., 1994, ApJ, 433, 1
- Valageas P., 2002, A&A, 382, 412
- Uhlemann C. et al., 2016, MNRAS, 460, 1529
- Barthelemy A. et al., 2020, MNRAS, 492, 3420
"""

import numpy as np
from .spherical_collapse import inverse_spherical_collapse, DELTA_C
from typing import Union

ArrayLike = Union[float, np.ndarray]


def rate_function_linear(delta_L: ArrayLike, sigma_L: float) -> ArrayLike:
    """Rate function for the linear (Gaussian) density field.

    Psi_L(delta_L) = delta_L^2 / (2 sigma_L^2)

    Parameters
    ----------
    delta_L : float or array
        Linear density contrast.
    sigma_L : float
        RMS of the linear density field smoothed at scale R.

    Returns
    -------
    float or array
        Rate function value.
    """
    return np.asarray(delta_L) ** 2 / (2 * sigma_L**2)


def rate_function_nonlinear(rho: ArrayLike, sigma_L: float) -> ArrayLike:
    """Rate function for the nonlinear density via contraction principle.

    Psi_NL(rho) = delta_L(rho)^2 / (2 sigma_L^2)

    where delta_L(rho) is the inverse spherical collapse.

    Parameters
    ----------
    rho : float or array
        Nonlinear density (rho = 1 + delta).
    sigma_L : float
        RMS of the linear density field.

    Returns
    -------
    float or array
        Rate function value.
    """
    delta_L = inverse_spherical_collapse(rho)
    return delta_L**2 / (2 * sigma_L**2)


def density_pdf_ldp(rho: ArrayLike, sigma_L: float) -> ArrayLike:
    """Predict the density PDF using the LDP + spherical collapse.

    P(rho) = (1 / sqrt(2 pi sigma_L^2)) * |d(delta_L)/d(rho)|
             * exp(-delta_L(rho)^2 / (2 sigma_L^2))

    Parameters
    ----------
    rho : float or array
        Nonlinear density values (must be > 0).
    sigma_L : float
        RMS of the linear density field.

    Returns
    -------
    float or array
        Predicted PDF values.
    """
    rho = np.asarray(rho, dtype=float)
    rho_safe = np.clip(rho, 1e-4, 1e10)

    # Inverse spherical collapse
    delta_L = inverse_spherical_collapse(rho_safe)

    # Jacobian |d(delta_L)/d(rho)| = rho^(-1/delta_c - 1)
    jacobian = np.abs(rho_safe ** (-1.0 / DELTA_C - 1.0))

    # Gaussian PDF of delta_L
    P_gauss = np.exp(-delta_L**2 / (2 * sigma_L**2)) / np.sqrt(
        2 * np.pi * sigma_L**2
    )

    return P_gauss * jacobian


def log_density_rate_function(A: ArrayLike, sigma_L: float) -> ArrayLike:
    """Rate function in log-density space A = ln(rho).

    Psi_A(A) = [delta_c * (1 - exp(-A/delta_c))]^2 / (2 sigma_L^2)

    This is nearly quadratic for |A| < 2, explaining why ln(rho)
    is approximately Gaussian (Uhlemann+ 2016).

    Parameters
    ----------
    A : float or array
        Log-density ln(rho).
    sigma_L : float
        RMS of the linear density field.

    Returns
    -------
    float or array
        Rate function value.
    """
    A = np.asarray(A, dtype=float)
    delta_L = DELTA_C * (1 - np.exp(-A / DELTA_C))
    return delta_L**2 / (2 * sigma_L**2)
