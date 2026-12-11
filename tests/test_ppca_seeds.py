"""Deterministic PPCA loading and common noise seeds."""

import numpy as np
import pytest

from CSP_JAX._ppca import ppca_seeds


@pytest.mark.parametrize(("requested", "q"), [(None, 3), (2, 2)])
def test_wide_ppca_matches_covariance_eigendecomposition(requested, q):
    n, p, H = 5, 9, 4
    X = np.random.default_rng(43).normal(size=(n, p))
    B, sigma2, info = ppca_seeds(X, H, ppca_q=requested)

    # Use the full feature covariance to include all p-n zero eigenvalues.
    # The sampler supplies prepared observations, so do not recenter here.
    prepared = X.astype(np.float32).astype(np.float64)
    values, vectors = np.linalg.eigh(prepared.T @ prepared / n)
    noise = values[:-q].mean()
    signal = values[::-1][:q] - noise
    axes = vectors[:, ::-1][:, :q]
    assert B.shape == (p, H) and sigma2.shape == (p,)
    assert B.dtype == sigma2.dtype == np.float32
    assert info["ppca_q"] == q and info["ppca_q_auto"] is (requested is None)
    assert info["numerical_rank"] == n and info["tail_columns"] == H - q
    assert info["noise_variance"] == pytest.approx(noise)
    np.testing.assert_allclose(sigma2, noise, rtol=1e-6)
    np.testing.assert_array_equal(B[:, q:], 0)
    # Check the individual principal axes up to sign, as well as their sum.
    np.testing.assert_allclose(np.abs(axes.T @ B[:, :q]), np.diag(np.sqrt(signal)),
                               atol=1e-6)
    np.testing.assert_allclose(B @ B.T, (axes * signal) @ axes.T, atol=1e-6)


def test_rank_limits_q_but_does_not_discard_residual_variance():
    X = np.zeros((4, 6))
    X[:, :4] = np.diag([8, 4, 2.0**-15, 2.0**-18])
    B, sigma2, info = ppca_seeds(X, H=6)
    assert info["rank_tolerance"] == pytest.approx(6 * np.finfo(np.float32).eps * 8)
    assert info["numerical_rank"] == 3 and info["ppca_q"] == 2
    # The last singular value is below the rank tolerance but carries energy.
    noise = (2.0**-30 + 2.0**-36) / (4 * (6 - 2))
    np.testing.assert_allclose(sigma2, noise, rtol=1e-6, atol=0)
    np.testing.assert_array_equal(B[:, 2:], 0)


def test_tied_noise_eigenvalue_can_give_a_zero_retained_loading():
    B, sigma2, info = ppca_seeds(np.diag([4, 2, 2, 2]), H=3)
    assert info["ppca_q"] == 2
    np.testing.assert_array_equal(sigma2, 1)
    np.testing.assert_allclose(B @ B.T, np.diag([3, 0, 0, 0]), atol=1e-6)
    np.testing.assert_array_equal(B[:, 1:], 0)


@pytest.mark.parametrize("X", [np.zeros((3, 4)), np.ones((3, 4)), np.eye(3, 1)])
def test_rank_below_two_has_no_admissible_positive_q(X):
    with pytest.raises(ValueError):
        ppca_seeds(X, H=2)


def test_noise_at_solver_floor_is_accepted():
    _, sigma2, _ = ppca_seeds(2.0**-31 * np.diag([2, 1]), H=2)
    np.testing.assert_array_equal(sigma2, np.sqrt(np.finfo(np.float32).tiny))


@pytest.mark.parametrize("scale", [1e-12, 1e20])
def test_noise_outside_solver_variance_range_is_rejected(scale):
    # Both inputs fit in float32. Their residual variances fall below the
    # Gibbs solver floor or overflow float32, respectively.
    with pytest.raises(ValueError):
        ppca_seeds(scale * np.diag([2, 1]), H=2)
