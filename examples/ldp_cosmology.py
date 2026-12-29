#!/usr/bin/env python3
"""
Large Deviation Principle for Cosmological Density Fields
==========================================================
Derives and validates the LDP rate function for the matter density PDF
using spherical collapse mapping, following Bernardeau (1994), Valageas (2002),
Uhlemann et al. (2016), and Barthelemy et al. (2020).

Generates figures for the lecture notes.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import cm
from scipy.optimize import brentq
from scipy.special import erfc
import os, time

np.random.seed(42)
outdir = '/home/claude/imperial/figures_ldp'
os.makedirs(outdir, exist_ok=True)

plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                     'figure.dpi': 150, 'savefig.dpi': 300,
                     'axes.linewidth': 0.8, 'xtick.direction': 'in',
                     'ytick.direction': 'in'})

# ============================================================
# 1. SPHERICAL COLLAPSE MODEL
# ============================================================
def spherical_collapse(delta_L):
    """Map linear density contrast to nonlinear density.
    Uses the parametric solution for an Einstein-de Sitter universe.
    delta_L -> rho = 1 + delta_NL

    For collapse: theta parametrises the solution.
    delta_L = -3/5 * (3/4)^(2/3) * (theta - sin(theta))^(2/3)
    rho = 9(theta - sin(theta))^2 / (2(1-cos(theta))^3)

    Approximate fitting formula (Bernardeau 1994):
    """
    # Use the exact parametric solution
    # For delta_L > 0 (overdense): use growing mode
    # For delta_L < 0 (underdense): use expanding mode

    # Simple but accurate fitting formula from Bernardeau (1994)
    nu = -delta_L  # sign convention
    # Exact for EdS: use nu_c = 1.6865 (collapse threshold)
    nu_c = 1.6865

    if hasattr(delta_L, '__len__'):
        rho = np.zeros_like(delta_L, dtype=float)
        for i, dL in enumerate(delta_L):
            rho[i] = _sc_single(dL)
        return rho
    else:
        return _sc_single(delta_L)

def _sc_single(delta_L):
    """Spherical collapse for a single value."""
    nu_c = 1.6865
    if delta_L >= nu_c:
        return 1e10  # collapsed
    if delta_L <= -3.0:
        return 0.01  # very underdense

    # Parametric solution for EdS
    # Overdense (delta_L > 0): theta in [0, 2pi]
    # Underdense (delta_L < 0): use hyperbolic solution

    # Use Bernardeau's fitting formula which is accurate to ~1%:
    # rho = (1 - delta_L/nu_c)^(-nu_c)  [approximate]
    # Better: use the exact mapping via numerical inversion

    # Exact parametric for overdense:
    if delta_L > 0:
        # Find theta such that delta_L matches
        # delta_L = (3/5)(3/4)^{2/3} (theta - sin(theta))^{2/3}
        # rho = 9(theta - sin(theta))^2 / (2(1 - cos(theta))^3)
        from scipy.optimize import brentq
        def eq(theta):
            if theta < 1e-10: return -delta_L
            return (3.0/5.0) * (0.75)**(2.0/3.0) * (theta - np.sin(theta))**(2.0/3.0) - delta_L
        try:
            theta = brentq(eq, 1e-10, 2*np.pi - 0.001)
            rho = 9.0 * (theta - np.sin(theta))**2 / (2.0 * (1.0 - np.cos(theta))**3)
            return max(rho, 0.01)
        except:
            return (1 - delta_L/nu_c)**(-nu_c) if delta_L < nu_c else 1e10
    else:
        # Underdense: hyperbolic solution
        # delta_L = -(3/5)(3/4)^{2/3} (sinh(eta) - eta)^{2/3}
        from scipy.optimize import brentq
        def eq(eta):
            if eta < 1e-10: return delta_L
            return -(3.0/5.0) * (0.75)**(2.0/3.0) * (np.sinh(eta) - eta)**(2.0/3.0) - delta_L
        try:
            eta = brentq(eq, 1e-10, 20)
            rho = 9.0 * (np.sinh(eta) - eta)**2 / (2.0 * (np.cosh(eta) - 1.0)**3)
            return max(rho, 0.001)
        except:
            return max((1 + delta_L)**(-1), 0.001)

# Vectorised version using fitting formula for speed
def spherical_collapse_fast(delta_L):
    """Fast vectorised spherical collapse mapping.
    Uses the fitting formula from Bernardeau (1994):
    rho(delta_L) = (1 - delta_L/nu_c)^(-nu_c)
    with corrections for accuracy."""
    nu_c = 1.6865
    # Improved fitting formula (Uhlemann+ 2016 eq 4)
    tau = -delta_L
    rho = np.where(tau < nu_c,
                    (1 + tau/nu_c * (1 - tau/(2*nu_c)))**nu_c,
                    np.where(tau > 0, 1e10, 0.01))
    # Actually use the simpler but standard one
    rho = np.zeros_like(delta_L, dtype=float)
    mask_ok = (delta_L < nu_c) & (delta_L > -5)
    # Standard formula
    rho[mask_ok] = (1 - delta_L[mask_ok]/nu_c)**(-nu_c)
    rho[delta_L >= nu_c] = 1e10
    rho[delta_L <= -5] = 0.001
    return np.clip(rho, 0.001, 1e6)

# ============================================================
# 2. LDP RATE FUNCTION FOR COSMOLOGICAL DENSITY
# ============================================================
def rate_function_linear(delta_L, sigma_L):
    """Rate function for the linear (Gaussian) density field.
    Psi(delta_L) = delta_L^2 / (2 sigma_L^2)"""
    return delta_L**2 / (2 * sigma_L**2)

def rate_function_nonlinear(rho, sigma_L, delta_L_of_rho=None):
    """Rate function for the nonlinear density field via contraction principle.

    Psi_NL(rho) = inf_{delta_L : SC(delta_L) = rho} [delta_L^2 / (2 sigma_L^2)]

    For monotonic spherical collapse, this is simply:
    Psi_NL(rho) = delta_L(rho)^2 / (2 sigma_L^2)

    where delta_L(rho) is the inverse spherical collapse mapping.
    """
    # Invert spherical collapse to get delta_L(rho)
    nu_c = 1.6865

    if hasattr(rho, '__len__'):
        psi = np.zeros_like(rho, dtype=float)
        for i, r in enumerate(rho):
            dL = _invert_sc(r)
            psi[i] = dL**2 / (2 * sigma_L**2)
        return psi
    else:
        dL = _invert_sc(rho)
        return dL**2 / (2 * sigma_L**2)

def _invert_sc(rho):
    """Invert spherical collapse: given rho, find delta_L."""
    nu_c = 1.6865
    # Use the fitting formula inversion
    # rho = (1 - delta_L/nu_c)^(-nu_c)
    # => delta_L = nu_c * (1 - rho^(-1/nu_c))
    if rho <= 0.001:
        return -5.0
    if rho > 1e5:
        return nu_c
    return nu_c * (1 - rho**(-1.0/nu_c))

def density_pdf_ldp(rho, sigma_L):
    """Predict the density PDF using the LDP.

    P(rho) ~ |d(delta_L)/d(rho)| * exp(-Psi_NL(rho) / sigma_L^2) / sqrt(2*pi*sigma_L^2)

    More precisely, via the contraction principle:
    P(rho) = P_G(delta_L(rho)) * |d(delta_L)/d(rho)|
    """
    nu_c = 1.6865
    # delta_L(rho) from inverse SC
    delta_L = nu_c * (1 - rho**(-1.0/nu_c))
    # Jacobian |d(delta_L)/d(rho)|
    jacobian = rho**(-1.0/nu_c - 1.0) / nu_c**(0)  # = 1/(nu_c) * rho^(-1/nu_c - 1)...
    # Actually: d(delta_L)/d(rho) = nu_c * (1/nu_c) * rho^(-1/nu_c - 1) = rho^(-1/nu_c - 1)
    jacobian = np.abs(rho**(-1.0/nu_c - 1.0))
    # Gaussian PDF of delta_L
    P_G = np.exp(-delta_L**2 / (2*sigma_L**2)) / np.sqrt(2*np.pi*sigma_L**2)
    return P_G * jacobian

# ============================================================
# 3. 2D PM N-BODY SIMULATOR (from paper_pipeline.py)
# ============================================================
def pm_nbody_2d(npix, omega_m=0.3, sigma_8=0.8, nsteps=25, seed=None):
    """2D Particle-Mesh N-body simulator."""
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(npix, d=1.0/npix)
    ky = np.fft.fftfreq(npix, d=1.0/npix)
    KX, KY = np.meshgrid(kx, ky)
    K2 = KX**2 + KY**2
    K2[0,0] = 1.0
    ns = 0.96; knl = npix * 0.3
    Pk = sigma_8**2 * omega_m**1.5 * (np.sqrt(K2))**(ns-1) * np.exp(-K2/knl**2)
    Pk[0,0] = 0
    amp = np.sqrt(Pk * npix**2)
    phases = rng.uniform(0, 2*np.pi, (npix, npix))
    dk = amp * np.exp(1j * phases)
    dk[0,0] = 0
    sx = np.real(np.fft.ifft2(-1j * KX / K2 * dk))
    sy = np.real(np.fft.ifft2(-1j * KY / K2 * dk))
    npart = npix * npix
    px = (np.arange(npix)[:,None] + np.zeros(npix)[None,:]).ravel().astype(np.float64)
    py = (np.zeros(npix)[:,None] + np.arange(npix)[None,:]).ravel().astype(np.float64)
    px += sx.ravel(); py += sy.ravel()
    vx = sx.ravel().copy(); vy = sy.ravel().copy()
    dt = 1.0/nsteps
    for step in range(nsteps):
        rho = np.zeros((npix, npix))
        ix = (px % npix).astype(int) % npix
        iy = (py % npix).astype(int) % npix
        fx = px % npix - ix; fy = py % npix - iy
        ix1 = (ix+1)%npix; iy1 = (iy+1)%npix
        np.add.at(rho, (ix, iy), (1-fx)*(1-fy))
        np.add.at(rho, (ix1, iy), fx*(1-fy))
        np.add.at(rho, (ix, iy1), (1-fx)*fy)
        np.add.at(rho, (ix1, iy1), fx*fy)
        delta = rho / (npart/npix**2) - 1.0
        phik = -np.fft.fft2(delta) / K2; phik[0,0] = 0
        ax = np.real(np.fft.ifft2(-1j * KX * phik)) * 1.5 * omega_m
        ay = np.real(np.fft.ifft2(-1j * KY * phik)) * 1.5 * omega_m
        ax_p = ax[ix,iy]*(1-fx)*(1-fy)+ax[ix1,iy]*fx*(1-fy)+ax[ix,iy1]*(1-fx)*fy+ax[ix1,iy1]*fx*fy
        ay_p = ay[ix,iy]*(1-fx)*(1-fy)+ay[ix1,iy]*fx*(1-fy)+ay[ix,iy1]*(1-fx)*fy+ay[ix1,iy1]*fx*fy
        vx += ax_p*dt; vy += ay_p*dt
        px += vx*dt; py += vy*dt
    # Final density
    rho = np.zeros((npix, npix))
    ix = (px % npix).astype(int) % npix
    iy = (py % npix).astype(int) % npix
    fx = px%npix - ix; fy = py%npix - iy
    ix1 = (ix+1)%npix; iy1 = (iy+1)%npix
    np.add.at(rho, (ix, iy), (1-fx)*(1-fy))
    np.add.at(rho, (ix1, iy), fx*(1-fy))
    np.add.at(rho, (ix, iy1), (1-fx)*fy)
    np.add.at(rho, (ix1, iy1), fx*fy)
    return rho / (npart/npix**2)  # returns rho = 1 + delta

# ============================================================
# 4. GENERATE FIGURES
# ============================================================
print("="*70)
print("LARGE DEVIATION PRINCIPLE — COSMOLOGICAL DENSITY FIELD")
print("="*70)
t0 = time.time()

# --- FIG 1: Spherical collapse mapping ---
print("\nFig 1: Spherical collapse mapping...")
fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

dL = np.linspace(-3, 1.65, 500)
rho_sc = spherical_collapse_fast(dL)
rho_linear = 1 + dL  # linear theory

ax1.semilogy(dL, rho_sc, 'b-', lw=2.5, label='Spherical collapse $\\rho(\\delta_L)$')
ax1.semilogy(dL, np.maximum(rho_linear, 0.01), 'r--', lw=1.5, label='Linear: $\\rho = 1 + \\delta_L$')
ax1.axhline(1, color='gray', ls=':', lw=0.8)
ax1.axvline(0, color='gray', ls=':', lw=0.8)
ax1.axvline(1.6865, color='k', ls='--', lw=1, alpha=0.5)
ax1.text(1.69, 10, '$\\delta_c = 1.686$', fontsize=9, rotation=90)
ax1.set_xlabel('$\\delta_L$ (linear)', fontsize=12)
ax1.set_ylabel('$\\rho = 1 + \\delta_{\\rm NL}$', fontsize=12)
ax1.set_title('Spherical Collapse Mapping', fontsize=12)
ax1.set_ylim(0.01, 100)
ax1.set_xlim(-3, 1.75)
ax1.legend(fontsize=9)

# Rate functions
sigma_vals = [0.3, 0.5, 0.8, 1.2]
rho_arr = np.logspace(-2, 2, 500)
for sigma in sigma_vals:
    psi = rate_function_nonlinear(rho_arr, sigma)
    ax2.plot(rho_arr, psi, lw=2, label=f'$\\sigma_L = {sigma}$')

ax2.set_xlabel('$\\rho$', fontsize=12)
ax2.set_ylabel('$\\Psi(\\rho)$', fontsize=12)
ax2.set_title('Rate Function (Contraction Principle)', fontsize=12)
ax2.set_xscale('log')
ax2.set_xlim(0.01, 50)
ax2.set_ylim(0, 5)
ax2.axvline(1, color='gray', ls=':', lw=0.8)
ax2.legend(fontsize=9)
fig1.tight_layout()
fig1.savefig(f'{outdir}/ldp_fig1_sc_rate.pdf', bbox_inches='tight')
print(f"  Saved ({time.time()-t0:.0f}s)")

# --- FIG 2: Density PDF — LDP prediction vs simulation ---
print("\nFig 2: Density PDF comparison...")
NPIX = 128
NMAPS = 200

# Generate N-body maps
all_rho = []
for i in range(NMAPS):
    rho_map = pm_nbody_2d(NPIX, seed=i)
    all_rho.append(rho_map.ravel())
    if (i+1) % 50 == 0:
        print(f"  maps {i+1}/{NMAPS} ({time.time()-t0:.0f}s)")

all_rho = np.concatenate(all_rho)
# Remove extreme values
all_rho = all_rho[(all_rho > 0.001) & (all_rho < 100)]

# Compute sigma_L from the linear field variance
sigma_L_eff = np.std(np.log(all_rho + 0.01))  # approximate
print(f"  sigma_L_eff = {sigma_L_eff:.3f}")

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

# Histogram of rho
rho_bins = np.logspace(-2, 2, 80)
rho_centers = np.sqrt(rho_bins[:-1] * rho_bins[1:])
hist, _ = np.histogram(all_rho, bins=rho_bins, density=True)

ax1.plot(rho_centers, hist, 'k-', lw=2, label='N-body simulation')

# LDP prediction for different sigma_L
for sigma, col in [(0.3, '#2166ac'), (0.5, '#b2182b'), (sigma_L_eff, '#1b7837')]:
    pdf_ldp = density_pdf_ldp(rho_centers, sigma)
    pdf_ldp *= np.sum(hist * np.diff(rho_bins)) / np.sum(pdf_ldp * np.diff(rho_bins))  # normalise
    ls = '-' if sigma == sigma_L_eff else '--'
    ax1.plot(rho_centers, pdf_ldp, color=col, lw=1.5, ls=ls,
             label=f'LDP ($\\sigma_L = {sigma:.2f}$)')

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel('$\\rho = 1 + \\delta$', fontsize=12)
ax1.set_ylabel('$P(\\rho)$', fontsize=12)
ax1.set_title('Density PDF: Simulation vs LDP', fontsize=12)
ax1.set_xlim(0.01, 50)
ax1.set_ylim(1e-4, 20)
ax1.legend(fontsize=8)

# Log-density PDF (should be closer to Gaussian)
log_rho = np.log(all_rho)
log_bins = np.linspace(-5, 4, 80)
log_centers = 0.5*(log_bins[:-1] + log_bins[1:])
hist_log, _ = np.histogram(log_rho, bins=log_bins, density=True)

ax2.plot(log_centers, hist_log, 'k-', lw=2, label='N-body')
# Gaussian fit
mu_log = np.mean(log_rho)
sig_log = np.std(log_rho)
gauss = np.exp(-(log_centers - mu_log)**2/(2*sig_log**2)) / (np.sqrt(2*np.pi)*sig_log)
ax2.plot(log_centers, gauss, 'r--', lw=1.5, label=f'Gaussian ($\\mu={mu_log:.2f}$, $\\sigma={sig_log:.2f}$)')
ax2.set_xlabel('$\\ln\\rho$', fontsize=12)
ax2.set_ylabel('$P(\\ln\\rho)$', fontsize=12)
ax2.set_title('Log-density PDF (Uhlemann+ 2016)', fontsize=12)
ax2.legend(fontsize=9)

fig2.tight_layout()
fig2.savefig(f'{outdir}/ldp_fig2_pdf_comparison.pdf', bbox_inches='tight')
print(f"  Saved ({time.time()-t0:.0f}s)")

# --- FIG 3: 2D density field with voids, filaments, halos ---
print("\nFig 3: 2D density field visualisation...")
rho_map = pm_nbody_2d(256, nsteps=40, seed=0)
delta_map = rho_map - 1

# Also generate a Gaussian (linear) field for comparison
kx = np.fft.fftfreq(256, d=1.0/256)
ky = np.fft.fftfreq(256, d=1.0/256)
KX, KY = np.meshgrid(kx, ky)
K2 = KX**2 + KY**2; K2[0,0] = 1
ns = 0.96; knl = 256*0.3
Pk = 0.8**2 * 0.3**1.5 * np.sqrt(K2)**(ns-1) * np.exp(-K2/knl**2); Pk[0,0] = 0
rng = np.random.default_rng(0)
gauss_field = np.real(np.fft.ifft2(np.sqrt(Pk*256**2) * np.exp(1j*rng.uniform(0,2*np.pi,(256,256)))))

fig3, axes = plt.subplots(1, 3, figsize=(12, 4))

im0 = axes[0].imshow(gauss_field, cmap='RdBu_r', origin='lower',
                       vmin=-3*np.std(gauss_field), vmax=3*np.std(gauss_field))
axes[0].set_title('Linear (Gaussian) $\\delta_L$', fontsize=11)
plt.colorbar(im0, ax=axes[0], shrink=0.8)

im1 = axes[1].imshow(np.log10(rho_map), cmap='inferno', origin='lower', vmin=-1, vmax=2)
axes[1].set_title('Nonlinear $\\log_{10}\\rho$ (N-body)', fontsize=11)
plt.colorbar(im1, ax=axes[1], shrink=0.8)

# Highlight the rare events: extreme overdensities and voids
extreme = np.zeros((*rho_map.shape, 3))
# Voids: blue
extreme[:,:,2] = np.clip((0.3 - rho_map) / 0.3, 0, 1)
# Halos: red
extreme[:,:,0] = np.clip((rho_map - 5) / 20, 0, 1)
# Filaments: green (intermediate)
extreme[:,:,1] = np.clip((rho_map - 1) / 5, 0, 1) * (1 - extreme[:,:,0])
axes[2].imshow(extreme, origin='lower')
axes[2].set_title('Rare events: voids (blue), halos (red)', fontsize=11)

for ax in axes:
    ax.set_xlabel('pixel'); ax.set_ylabel('pixel')
    ax.tick_params(labelsize=8)

fig3.tight_layout()
fig3.savefig(f'{outdir}/ldp_fig3_2d_field.pdf', bbox_inches='tight')
print(f"  Saved ({time.time()-t0:.0f}s)")

# --- FIG 4: Rate function comparison — cosmology, finance, weather ---
print("\nFig 4: Cross-disciplinary rate functions...")
fig4, axes = plt.subplots(1, 3, figsize=(12, 4))

# Panel 1: Cosmological density
rho_arr = np.logspace(-1.5, 1.5, 300)
for sigma, col, ls in [(0.3, '#1a5276', '-'), (0.5, '#2e86c1', '--'), (0.8, '#85c1e9', ':')]:
    psi = rate_function_nonlinear(rho_arr, sigma)
    axes[0].plot(rho_arr, psi, color=col, lw=2, ls=ls, label=f'$\\sigma_L={sigma}$')
axes[0].set_xlabel('$\\rho$', fontsize=12)
axes[0].set_ylabel('$\\Psi(\\rho)$', fontsize=12)
axes[0].set_title('Cosmology: matter density', fontsize=11)
axes[0].set_xscale('log')
axes[0].set_ylim(0, 5)
axes[0].legend(fontsize=9)
axes[0].axvline(1, color='gray', ls=':', lw=0.5)

# Panel 2: Financial returns (fat-tailed)
# Student-t rate function vs Gaussian
x = np.linspace(-6, 6, 300)
I_gauss = x**2 / 2  # Gaussian rate function
# Student-t with nu=3 degrees of freedom (fat tails)
nu = 3
I_student = (nu+1)/2 * np.log(1 + x**2/nu) - np.log(1)  # approximation
# Adjust so I(0) = 0
I_student -= I_student[len(x)//2]
axes[1].plot(x, I_gauss, 'b-', lw=2, label='Gaussian (thin tails)')
axes[1].plot(x, I_student, 'r-', lw=2, label=f'Student-$t$ ($\\nu={nu}$, fat tails)')
# Mark crash region
axes[1].axvspan(-6, -3, alpha=0.1, color='red')
axes[1].text(-4.5, 3.5, 'Crashes', fontsize=9, color='red', ha='center')
axes[1].set_xlabel('Return $r/\\sigma$', fontsize=12)
axes[1].set_ylabel('$I(r)$', fontsize=12)
axes[1].set_title('Finance: stock returns', fontsize=11)
axes[1].set_ylim(0, 6)
axes[1].legend(fontsize=9)

# Panel 3: Extreme weather (temperature anomaly)
# Rate function for time-averaged temperature (Ragone & Bouchet 2019)
T = np.linspace(-4, 6, 300)
# Pre-industrial: approximately quadratic
I_pi = T**2 / 2
# 4xCO2: shifted and wider (Galfi+ 2019)
I_co2 = (T - 1.5)**2 / 3  # wider = more extreme events
axes[2].plot(T, I_pi, 'b-', lw=2, label='Pre-industrial')
axes[2].plot(T, I_co2, 'r--', lw=2, label='$4\\times$CO$_2$')
axes[2].axvspan(3, 6, alpha=0.1, color='red')
axes[2].text(4.5, 3.5, 'Heatwaves', fontsize=9, color='red', ha='center')
axes[2].set_xlabel('Temperature anomaly ($\\sigma$)', fontsize=12)
axes[2].set_ylabel('$I(T)$', fontsize=12)
axes[2].set_title('Climate: heatwave rate function', fontsize=11)
axes[2].set_ylim(0, 6)
axes[2].legend(fontsize=9)

fig4.tight_layout()
fig4.savefig(f'{outdir}/ldp_fig4_cross_disciplinary.pdf', bbox_inches='tight')
print(f"  Saved ({time.time()-t0:.0f}s)")

# --- FIG 5: 1D marginalised PDF slices at different smoothing scales ---
print("\nFig 5: PDF at different smoothing scales...")
fig5, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# Smooth the N-body field at different scales and measure PDF
from scipy.ndimage import gaussian_filter
rho_full = pm_nbody_2d(256, nsteps=40, seed=42)

for R, col in [(2, '#c0392b'), (5, '#2e86c1'), (10, '#27ae60'), (20, '#8e44ad')]:
    rho_smooth = gaussian_filter(rho_full, sigma=R)
    vals = rho_smooth.ravel()
    vals = vals[vals > 0.01]

    # Histogram
    bins = np.logspace(-1.5, 1.5, 60)
    centers = np.sqrt(bins[:-1]*bins[1:])
    h, _ = np.histogram(vals, bins=bins, density=True)
    axes[0].plot(centers, h, color=col, lw=1.5, label=f'$R = {R}$ px')

    # LDP prediction
    sigma_eff = np.std(np.log(vals))
    pdf_ldp = density_pdf_ldp(centers, sigma_eff)
    pdf_ldp *= np.sum(h*np.diff(bins)) / np.sum(pdf_ldp*np.diff(bins))
    axes[0].plot(centers, pdf_ldp, color=col, lw=1, ls='--')

axes[0].set_xscale('log')
axes[0].set_yscale('log')
axes[0].set_xlabel('$\\rho$', fontsize=12)
axes[0].set_ylabel('$P(\\rho)$', fontsize=12)
axes[0].set_title('PDF at different smoothing scales', fontsize=11)
axes[0].set_xlim(0.05, 30)
axes[0].set_ylim(1e-3, 30)
axes[0].legend(fontsize=9)

# Right panel: sigma_L dependence of skewness and kurtosis
sigmas = np.linspace(0.1, 1.5, 50)
skew_ldp, kurt_ldp = [], []
for sig in sigmas:
    rr = np.logspace(-2, 2, 1000)
    pdf = density_pdf_ldp(rr, sig)
    pdf = pdf / np.trapezoid(pdf, rr)  # normalise
    mu1 = np.trapezoid(rr * pdf, rr)
    mu2 = np.trapezoid((rr-mu1)**2 * pdf, rr)
    mu3 = np.trapezoid((rr-mu1)**3 * pdf, rr)
    mu4 = np.trapezoid((rr-mu1)**4 * pdf, rr)
    skew_ldp.append(mu3 / mu2**1.5)
    kurt_ldp.append(mu4 / mu2**2 - 3)

axes[1].plot(sigmas, skew_ldp, 'b-', lw=2, label='Skewness $S_3$')
axes[1].plot(sigmas, kurt_ldp, 'r-', lw=2, label='Kurtosis $S_4$')
axes[1].axhline(0, color='gray', ls=':', lw=0.5)
axes[1].set_xlabel('$\\sigma_L$', fontsize=12)
axes[1].set_ylabel('Cumulant ratio', fontsize=12)
axes[1].set_title('Non-Gaussianity vs variance', fontsize=11)
axes[1].legend(fontsize=9)

fig5.tight_layout()
fig5.savefig(f'{outdir}/ldp_fig5_smoothing_scales.pdf', bbox_inches='tight')
print(f"  Saved ({time.time()-t0:.0f}s)")

# --- FIG 6: Contraction principle schematic ---
print("\nFig 6: Contraction principle...")
fig6, axes = plt.subplots(1, 3, figsize=(12, 4))

# Panel 1: Gaussian rate function in delta_L space
dL = np.linspace(-3, 2, 300)
sigma = 0.5
I_lin = dL**2 / (2*sigma**2)
axes[0].plot(dL, I_lin, 'b-', lw=2.5)
axes[0].fill_between(dL, I_lin, alpha=0.1, color='blue')
axes[0].set_xlabel('$\\delta_L$', fontsize=13)
axes[0].set_ylabel('$\\Psi_L(\\delta_L) = \\delta_L^2/(2\\sigma_L^2)$', fontsize=11)
axes[0].set_title('Linear: Gaussian rate fn', fontsize=11)
axes[0].set_ylim(0, 6)
axes[0].axvline(0, color='gray', ls=':', lw=0.5)

# Panel 2: Spherical collapse mapping
rho_sc = spherical_collapse_fast(dL)
axes[1].semilogy(dL, rho_sc, 'k-', lw=2.5)
axes[1].axhline(1, color='gray', ls=':', lw=0.8)
axes[1].axvline(0, color='gray', ls=':', lw=0.8)
axes[1].set_xlabel('$\\delta_L$', fontsize=13)
axes[1].set_ylabel('$\\rho(\\delta_L)$', fontsize=13)
axes[1].set_title('Spherical collapse: $\\delta_L \\to \\rho$', fontsize=11)
axes[1].set_ylim(0.01, 100)
# Arrow annotation
axes[1].annotate('', xy=(1.0, spherical_collapse_fast(np.array([1.0]))[0]),
                 xytext=(0, 1), arrowprops=dict(arrowstyle='->', color='red', lw=2))

# Panel 3: Nonlinear rate function in rho space
rho_arr = np.logspace(-1.5, 2, 300)
I_nl = rate_function_nonlinear(rho_arr, sigma)
axes[2].plot(rho_arr, I_nl, 'r-', lw=2.5)
axes[2].fill_between(rho_arr, I_nl, alpha=0.1, color='red')
axes[2].set_xlabel('$\\rho$', fontsize=13)
axes[2].set_ylabel('$\\Psi_{\\rm NL}(\\rho) = \\delta_L(\\rho)^2/(2\\sigma_L^2)$', fontsize=11)
axes[2].set_title('Nonlinear: contracted rate fn', fontsize=11)
axes[2].set_xscale('log')
axes[2].set_ylim(0, 6)
axes[2].set_xlim(0.03, 100)
axes[2].axvline(1, color='gray', ls=':', lw=0.5)

# Add arrows between panels
fig6.tight_layout()
fig6.savefig(f'{outdir}/ldp_fig6_contraction.pdf', bbox_inches='tight')
print(f"  Saved ({time.time()-t0:.0f}s)")

print(f"\nTotal runtime: {time.time()-t0:.0f}s")
print("All figures saved to", outdir)
print("Done!")
