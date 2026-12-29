"""Ising model — 1D (exact) and 2D (Monte Carlo).

Demonstrates the phase transition / model selection / hypothesis testing
correspondence.
"""

import numpy as np
from typing import Optional


def ising_1d_exact(beta: float, h: float = 0.0, J: float = 1.0):
    """Exact solution of the 1D Ising model via transfer matrix.

    Parameters
    ----------
    beta : float
        Inverse temperature 1/(k_B T).
    h : float
        External magnetic field.
    J : float
        Coupling constant.

    Returns
    -------
    dict with keys: free_energy, magnetisation, susceptibility, entropy
    """
    lam_plus = np.exp(beta * J) * np.cosh(beta * h) + np.sqrt(
        np.exp(2 * beta * J) * np.sinh(beta * h) ** 2 + np.exp(-2 * beta * J)
    )
    f = -np.log(lam_plus) / beta

    # Magnetisation
    denom = np.sqrt(np.sinh(beta * h) ** 2 + np.exp(-4 * beta * J))
    m = np.sinh(beta * h) / denom if denom > 1e-15 else 0.0

    # Susceptibility
    chi = beta * np.exp(2 * beta * J) if abs(h) < 1e-10 else beta * (1 - m**2)

    # Entropy
    S = beta * (f + np.log(lam_plus) / beta)  # S = beta*(E - F)

    return {"free_energy": f, "magnetisation": m, "susceptibility": chi, "entropy": S}


def ising_2d_mc(
    Nx: int = 50,
    Ny: int = 50,
    T: float = 2.0,
    J: float = 1.0,
    h: float = 0.0,
    n_sweeps: int = 1000,
    n_warmup: int = 500,
    seed: Optional[int] = None,
) -> dict:
    """2D Ising model via Metropolis Monte Carlo.

    Parameters
    ----------
    Nx, Ny : int
        Lattice dimensions.
    T : float
        Temperature.
    J : float
        Coupling constant.
    h : float
        External field.
    n_sweeps : int
        Number of measurement sweeps.
    n_warmup : int
        Warmup sweeps (discarded).
    seed : int, optional
        Random seed.

    Returns
    -------
    dict with keys: grid, magnetisation, energy, specific_heat, susceptibility
    """
    rng = np.random.default_rng(seed)
    beta = 1.0 / T

    # Initialise random spins
    grid = rng.choice([-1, 1], size=(Ny, Nx))

    def sweep():
        for y in range(Ny):
            for x in range(Nx):
                nn = (
                    grid[(y + 1) % Ny, x]
                    + grid[(y - 1) % Ny, x]
                    + grid[y, (x + 1) % Nx]
                    + grid[y, (x - 1) % Nx]
                )
                dE = 2 * J * grid[y, x] * nn + 2 * h * grid[y, x]
                if dE < 0 or rng.random() < np.exp(-beta * dE):
                    grid[y, x] *= -1

    # Warmup
    for _ in range(n_warmup):
        sweep()

    # Measurement
    mags, energies = [], []
    for _ in range(n_sweeps):
        sweep()
        m = np.mean(grid)
        mags.append(m)
        # Energy
        E = 0.0
        for y in range(Ny):
            for x in range(Nx):
                E -= J * grid[y, x] * (grid[(y + 1) % Ny, x] + grid[y, (x + 1) % Nx])
                E -= h * grid[y, x]
        energies.append(E / (Nx * Ny))

    mags = np.array(mags)
    energies = np.array(energies)

    return {
        "grid": grid.copy(),
        "magnetisation": np.mean(np.abs(mags)),
        "mag_array": mags,
        "energy": np.mean(energies),
        "specific_heat": beta**2 * np.var(energies) * Nx * Ny,
        "susceptibility": beta * np.var(mags) * Nx * Ny,
    }


# Onsager exact critical temperature for 2D square lattice
T_C_ONSAGER = 2.0 / np.log(1 + np.sqrt(2))  # ≈ 2.269
