"""2D Particle-Mesh N-body simulator for cosmological density fields.

Generates 2D convergence maps with realistic non-Gaussian structure
(filaments, halos, voids) from gravitational evolution.
"""

import numpy as np
from typing import Optional


def pm_nbody_2d(
    npix: int = 128,
    omega_m: float = 0.3,
    sigma_8: float = 0.8,
    nsteps: int = 25,
    seed: Optional[int] = None,
) -> np.ndarray:
    """2D Particle-Mesh N-body simulator.

    Parameters
    ----------
    npix : int
        Grid size (npix x npix).
    omega_m : float
        Matter density parameter.
    sigma_8 : float
        RMS density fluctuation at 8 Mpc/h.
    nsteps : int
        Number of PM time steps.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Density field rho = 1 + delta, shape (npix, npix).
    """
    rng = np.random.default_rng(seed)

    # Fourier grid
    kx = np.fft.fftfreq(npix, d=1.0 / npix)
    ky = np.fft.fftfreq(npix, d=1.0 / npix)
    KX, KY = np.meshgrid(kx, ky)
    K2 = KX**2 + KY**2
    K2[0, 0] = 1.0  # avoid division by zero

    # Power spectrum
    ns = 0.96
    knl = npix * 0.3
    Pk = sigma_8**2 * omega_m**1.5 * np.sqrt(K2) ** (ns - 1) * np.exp(-K2 / knl**2)
    Pk[0, 0] = 0

    # Generate Gaussian IC with Zeldovich displacements
    amp = np.sqrt(Pk * npix**2)
    phases = rng.uniform(0, 2 * np.pi, (npix, npix))
    dk = amp * np.exp(1j * phases)
    dk[0, 0] = 0

    sx = np.real(np.fft.ifft2(-1j * KX / K2 * dk))
    sy = np.real(np.fft.ifft2(-1j * KY / K2 * dk))

    # Particle positions and velocities
    npart = npix * npix
    px = (np.arange(npix)[:, None] + np.zeros(npix)[None, :]).ravel().astype(np.float64)
    py = (np.zeros(npix)[:, None] + np.arange(npix)[None, :]).ravel().astype(np.float64)
    px += sx.ravel()
    py += sy.ravel()
    vx = sx.ravel().copy()
    vy = sy.ravel().copy()

    dt = 1.0 / nsteps

    for _ in range(nsteps):
        # CIC deposit
        rho = np.zeros((npix, npix))
        ix = (px % npix).astype(int) % npix
        iy = (py % npix).astype(int) % npix
        fx = px % npix - ix
        fy = py % npix - iy
        ix1 = (ix + 1) % npix
        iy1 = (iy + 1) % npix

        np.add.at(rho, (ix, iy), (1 - fx) * (1 - fy))
        np.add.at(rho, (ix1, iy), fx * (1 - fy))
        np.add.at(rho, (ix, iy1), (1 - fx) * fy)
        np.add.at(rho, (ix1, iy1), fx * fy)

        # Solve Poisson equation
        delta = rho / (npart / npix**2) - 1.0
        phik = -np.fft.fft2(delta) / K2
        phik[0, 0] = 0

        # Force interpolation (CIC)
        ax_grid = np.real(np.fft.ifft2(-1j * KX * phik)) * 1.5 * omega_m
        ay_grid = np.real(np.fft.ifft2(-1j * KY * phik)) * 1.5 * omega_m

        ax_p = (
            ax_grid[ix, iy] * (1 - fx) * (1 - fy)
            + ax_grid[ix1, iy] * fx * (1 - fy)
            + ax_grid[ix, iy1] * (1 - fx) * fy
            + ax_grid[ix1, iy1] * fx * fy
        )
        ay_p = (
            ay_grid[ix, iy] * (1 - fx) * (1 - fy)
            + ay_grid[ix1, iy] * fx * (1 - fy)
            + ay_grid[ix, iy1] * (1 - fx) * fy
            + ay_grid[ix1, iy1] * fx * fy
        )

        vx += ax_p * dt
        vy += ay_p * dt
        px += vx * dt
        py += vy * dt

    # Final density
    rho = np.zeros((npix, npix))
    ix = (px % npix).astype(int) % npix
    iy = (py % npix).astype(int) % npix
    fx = px % npix - ix
    fy = py % npix - iy
    ix1 = (ix + 1) % npix
    iy1 = (iy + 1) % npix

    np.add.at(rho, (ix, iy), (1 - fx) * (1 - fy))
    np.add.at(rho, (ix1, iy), fx * (1 - fy))
    np.add.at(rho, (ix, iy1), (1 - fx) * fy)
    np.add.at(rho, (ix1, iy1), fx * fy)

    return rho / (npart / npix**2)
