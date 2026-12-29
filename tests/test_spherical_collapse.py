"""Tests for spherical collapse model."""

import numpy as np
import pytest
from ldp.spherical_collapse import (
    spherical_collapse,
    inverse_spherical_collapse,
    DELTA_C,
)


class TestSphericalCollapse:
    def test_mean_density(self):
        """delta_L = 0 should give rho = 1."""
        assert spherical_collapse(0.0) == pytest.approx(1.0, rel=1e-3)

    def test_overdense(self):
        """Positive delta_L should give rho > 1."""
        rho = spherical_collapse(np.array([0.5, 1.0, 1.5]))
        assert np.all(rho > 1.0)

    def test_underdense(self):
        """Negative delta_L should give rho < 1."""
        rho = spherical_collapse(np.array([-0.5, -1.0, -2.0]))
        assert np.all(rho < 1.0)
        assert np.all(rho > 0.0)

    def test_collapse_threshold(self):
        """rho should diverge as delta_L -> delta_c."""
        rho = spherical_collapse(np.array([1.68]))
        assert rho[0] > 100

    def test_monotonic(self):
        """SC mapping should be monotonically increasing."""
        dL = np.linspace(-3, 1.5, 100)
        rho = spherical_collapse(dL)
        assert np.all(np.diff(rho) > 0)


class TestInverseSphericalCollapse:
    def test_roundtrip(self):
        """inverse(SC(delta_L)) should return delta_L."""
        dL_orig = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
        rho = spherical_collapse(dL_orig)
        dL_recovered = inverse_spherical_collapse(rho)
        np.testing.assert_allclose(dL_recovered, dL_orig, rtol=1e-3)

    def test_mean_density(self):
        """rho = 1 should give delta_L = 0."""
        assert inverse_spherical_collapse(1.0) == pytest.approx(0.0, abs=1e-3)

    def test_void(self):
        """rho << 1 should give delta_L < 0."""
        assert inverse_spherical_collapse(0.1) < 0

    def test_halo(self):
        """rho >> 1 should give delta_L close to delta_c."""
        dL = inverse_spherical_collapse(100.0)
        assert dL > 1.5
        assert dL < DELTA_C
