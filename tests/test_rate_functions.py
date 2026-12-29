"""Tests for rate functions."""

import numpy as np
import pytest
from ldp.rate_functions import (
    cramer_gaussian,
    cramer_bernoulli,
    cramer_exponential,
    cramer_poisson,
    kl_divergence,
)


class TestCramerGaussian:
    def test_zero_at_mean(self):
        assert cramer_gaussian(0.0, mu=0.0) == 0.0
        assert cramer_gaussian(5.0, mu=5.0) == 0.0

    def test_symmetric(self):
        assert cramer_gaussian(1.0) == pytest.approx(cramer_gaussian(-1.0))

    def test_quadratic(self):
        assert cramer_gaussian(2.0, sigma=1.0) == pytest.approx(2.0)

    def test_sigma_scaling(self):
        assert cramer_gaussian(1.0, sigma=2.0) == pytest.approx(0.125)


class TestCramerBernoulli:
    def test_zero_at_p(self):
        assert cramer_bernoulli(0.5, p=0.5) == pytest.approx(0.0, abs=1e-10)
        assert cramer_bernoulli(0.3, p=0.3) == pytest.approx(0.0, abs=1e-10)

    def test_non_negative(self):
        x = np.linspace(0.01, 0.99, 100)
        assert np.all(cramer_bernoulli(x, p=0.5) >= -1e-10)

    def test_is_kl_divergence(self):
        # I(x) for Bernoulli should equal KL(Bern(x) || Bern(p))
        p = 0.4
        x = 0.7
        kl = x * np.log(x / p) + (1 - x) * np.log((1 - x) / (1 - p))
        assert cramer_bernoulli(x, p=p) == pytest.approx(kl, rel=1e-10)


class TestCramerExponential:
    def test_zero_at_mean(self):
        # Mean of Exp(lambda) is 1/lambda
        assert cramer_exponential(1.0, lam=1.0) == pytest.approx(0.0, abs=1e-10)
        assert cramer_exponential(0.5, lam=2.0) == pytest.approx(0.0, abs=1e-10)

    def test_non_negative(self):
        x = np.linspace(0.01, 10, 100)
        assert np.all(cramer_exponential(x) >= -1e-10)


class TestCramerPoisson:
    def test_zero_at_mean(self):
        assert cramer_poisson(3.0, mu=3.0) == pytest.approx(0.0, abs=1e-10)

    def test_non_negative(self):
        x = np.linspace(0.1, 20, 100)
        assert np.all(cramer_poisson(x, mu=5.0) >= -1e-10)


class TestKLDivergence:
    def test_zero_for_identical(self):
        p = np.array([0.3, 0.7])
        assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-10)

    def test_non_negative(self):
        p = np.array([0.2, 0.8])
        q = np.array([0.5, 0.5])
        assert kl_divergence(p, q) >= 0

    def test_asymmetric(self):
        p = np.array([0.2, 0.8])
        q = np.array([0.5, 0.5])
        assert kl_divergence(p, q) != pytest.approx(kl_divergence(q, p))
