"""Rate functions for common distributions.

Each rate function I(x) satisfies the LDP: P(X_bar ≈ x) ~ exp(-n * I(x)).
The rate function is the Legendre-Fenchel transform of the cumulant
generating function: I(x) = sup_t [tx - Lambda(t)].

References
----------
- Touchette H., 2009, Phys. Rep., 478, 1
- Dembo A., Zeitouni O., 1998, Large Deviations Techniques and Applications
"""

import numpy as np
from typing import Union

ArrayLike = Union[float, np.ndarray]


def cramer_gaussian(x: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> ArrayLike:
    """Rate function for Gaussian distribution N(mu, sigma^2).

    I(x) = (x - mu)^2 / (2 sigma^2)

    Parameters
    ----------
    x : float or array
        Point(s) at which to evaluate the rate function.
    mu : float
        Mean of the Gaussian.
    sigma : float
        Standard deviation.

    Returns
    -------
    float or array
        Rate function value(s).
    """
    return (x - mu) ** 2 / (2 * sigma**2)


def cramer_bernoulli(x: ArrayLike, p: float = 0.5) -> ArrayLike:
    """Rate function for Bernoulli distribution Bern(p).

    I(x) = x ln(x/p) + (1-x) ln((1-x)/(1-p))

    This is the KL divergence D_KL(Bern(x) || Bern(p)).

    Parameters
    ----------
    x : float or array
        Point(s) in (0, 1) at which to evaluate.
    p : float
        Success probability, in (0, 1).

    Returns
    -------
    float or array
        Rate function value(s).
    """
    x = np.asarray(x, dtype=float)
    result = np.full_like(x, np.inf)
    mask = (x > 0) & (x < 1)
    xm = x[mask]
    result[mask] = xm * np.log(xm / p) + (1 - xm) * np.log((1 - xm) / (1 - p))
    # Boundary values
    result[x == 0] = -np.log(1 - p)
    result[x == 1] = -np.log(p)
    return result


def cramer_exponential(x: ArrayLike, lam: float = 1.0) -> ArrayLike:
    """Rate function for Exponential distribution Exp(lambda).

    I(x) = lambda * x - 1 - ln(lambda * x)   for x > 0

    Parameters
    ----------
    x : float or array
        Point(s) > 0.
    lam : float
        Rate parameter.

    Returns
    -------
    float or array
        Rate function value(s).
    """
    x = np.asarray(x, dtype=float)
    result = np.full_like(x, np.inf)
    mask = x > 0
    xm = x[mask]
    result[mask] = lam * xm - 1 - np.log(lam * xm)
    return result


def cramer_poisson(x: ArrayLike, mu: float = 1.0) -> ArrayLike:
    """Rate function for Poisson distribution Poi(mu).

    I(x) = x ln(x/mu) - x + mu   for x > 0

    Parameters
    ----------
    x : float or array
        Point(s) >= 0.
    mu : float
        Mean of the Poisson.

    Returns
    -------
    float or array
        Rate function value(s).
    """
    x = np.asarray(x, dtype=float)
    result = np.full_like(x, np.inf)
    mask = x > 0
    xm = x[mask]
    result[mask] = xm * np.log(xm / mu) - xm + mu
    result[x == 0] = mu
    return result


def kl_divergence(p: ArrayLike, q: ArrayLike) -> float:
    """Kullback-Leibler divergence D_KL(p || q).

    D_KL(p || q) = sum_i p_i ln(p_i / q_i)

    Parameters
    ----------
    p, q : array-like
        Probability distributions (must sum to 1).

    Returns
    -------
    float
        KL divergence (non-negative; zero iff p == q).
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def cgf_gaussian(t: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> ArrayLike:
    """Cumulant generating function for N(mu, sigma^2).

    Lambda(t) = mu*t + sigma^2 * t^2 / 2
    """
    return mu * t + sigma**2 * t**2 / 2


def cgf_bernoulli(t: ArrayLike, p: float = 0.5) -> ArrayLike:
    """Cumulant generating function for Bern(p).

    Lambda(t) = ln(1 - p + p * exp(t))
    """
    return np.log(1 - p + p * np.exp(t))
