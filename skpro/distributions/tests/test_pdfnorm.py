"""Tests for exact pdfnorm formulas."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from skpro.distributions import (
    IID,
    Cauchy,
    Exponential,
    Laplace,
    Logistic,
    Normal,
    Uniform,
)
from skpro.tests.test_switch import run_test_module_changed

# distribution, and the points at which to split the numerical integral
CASES = [
    (Normal(mu=1.5, sigma=0.7), [-np.inf, 1.5, np.inf]),
    (Laplace(mu=-2.0, scale=1.8), [-np.inf, -2.0, np.inf]),
    # finite limits, because pdf is nan far in the left tail (#1334),
    # the tail mass beyond 80 scales is negligible
    (Logistic(mu=0.5, scale=2.5), [-199.5, 0.5, 200.5]),
    (Uniform(lower=-1, upper=3), [-1, 3]),
    (Exponential(rate=3), [0, np.inf]),
]
IDS = [type(distr).__name__ for distr, _ in CASES]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("a", [0.5, 1.5, 2, 3, 10])
@pytest.mark.parametrize("distr,breaks", CASES, ids=IDS)
def test_pdfnorm_matches_numerical_integral(distr, breaks, a):
    """Test that pdfnorm is exact and equals the integral of pdf ** a."""
    expected = sum(
        quad(lambda x: distr.pdf(x) ** a, lower, upper)[0]
        for lower, upper in zip(breaks[:-1], breaks[1:])
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the sampling fallback warns
        result = distr.pdfnorm(a=a)

    assert "pdfnorm" in distr.get_tag("capabilities:exact")
    assert np.isclose(result, expected, rtol=1e-7)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_pdfnorm_array_and_iid():
    """Test entry-wise values, labels, and forwarding through IID."""
    index = pd.Index(["r1", "r2"])
    columns = pd.Index(["x", "y", "z"])
    # sigma is broadcast over the rows
    sigma = np.array([1.0, 2.0, 4.0])
    distr = Normal(mu=np.zeros((2, 3)), sigma=sigma, index=index, columns=columns)
    expected = np.tile(1 / (2 * sigma * np.sqrt(np.pi)), (2, 1))

    result = distr.pdfnorm()

    pd.testing.assert_frame_equal(
        result, pd.DataFrame(expected, index=index, columns=columns)
    )

    iid = IID(Normal(mu=0, sigma=2), index=index, columns=columns)

    np.testing.assert_allclose(iid.pdfnorm(), 1 / (4 * np.sqrt(np.pi)))
    assert iid.pdfnorm().shape == (2, 3)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_pdfnorm_large_a_does_not_overflow():
    """Test a case where scale ** (1 - a) overflows, but the result is finite."""
    result = Logistic(mu=0, scale=0.01).pdfnorm(a=200)

    assert np.isclose(result, 9.713217247612402e276, rtol=1e-10)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("a", [0, -1])
def test_pdfnorm_rejects_non_positive_a(a):
    """Test that a <= 0 raises, for exact and sampling implementations."""
    for distr in [Laplace(mu=0, scale=1), Cauchy(mu=0, scale=1)]:
        with pytest.raises(ValueError, match="must be positive"):
            distr.pdfnorm(a=a)
