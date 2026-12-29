"""Tests for density PDF prediction."""

import numpy as np
import pytest
from ldp.density_pdf import density_pdf_ldp, rate_function_nonlinear


class TestDensityPDF:
    def test_normalisation(self):
        """PDF should integrate to approximately 1."""
        rho = np.logspace(-2, 2, 1000)
        pdf = density_pdf_ldp(rho, sigma_L=0.5)
        integral = np.trapezoid(pdf, rho)
        assert integral == pytest.approx(1.0, rel=0.1)

    def test_non_negative(self):
        """PDF should be non-negative everywhere."""
        rho = np.logspace(-3, 3, 1000)
        pdf = density_pdf_ldp(rho, sigma_L=0.3)
        assert np.all(pdf >= 0)

    def test_peak_near_one(self):
        """PDF should peak near rho = 1 for small sigma."""
        rho = np.logspace(-1, 1, 500)
        pdf = density_pdf_ldp(rho, sigma_L=0.1)
        peak_rho = rho[np.argmax(pdf)]
        assert 0.5 < peak_rho < 2.0

    def test_wider_for_larger_sigma(self):
        """Larger sigma_L should give a wider PDF."""
        rho = np.logspace(-2, 2, 500)
        pdf_narrow = density_pdf_ldp(rho, sigma_L=0.2)
        pdf_wide = density_pdf_ldp(rho, sigma_L=0.8)
        # Width measured by std of log(rho)
        m1 = np.trapezoid(np.log(rho) * pdf_narrow, rho)
        m2 = np.trapezoid(np.log(rho) * pdf_wide, rho)
        v1 = np.trapezoid((np.log(rho) - m1) ** 2 * pdf_narrow, rho)
        v2 = np.trapezoid((np.log(rho) - m2) ** 2 * pdf_wide, rho)
        assert v2 > v1


class TestRateFunctionNonlinear:
    def test_zero_at_one(self):
        """Rate function should be zero at rho = 1 (mean density)."""
        assert rate_function_nonlinear(1.0, sigma_L=0.5) == pytest.approx(
            0.0, abs=1e-3
        )

    def test_non_negative(self):
        """Rate function should be non-negative."""
        rho = np.logspace(-2, 2, 100)
        psi = rate_function_nonlinear(rho, sigma_L=0.5)
        assert np.all(psi >= -1e-10)

    def test_convex(self):
        """Rate function should be convex."""
        rho = np.logspace(-1, 1, 100)
        psi = rate_function_nonlinear(rho, sigma_L=0.5)
        # Second derivative should be non-negative (approximately)
        d2 = np.diff(psi, 2)
        # Allow small numerical noise
        assert np.sum(d2 < -0.01) < 5
