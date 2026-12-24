"""Recover each affine Gaussian sampler's joint moments without Monte Carlo."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from CSP_JAX.B_sample import B_sample
from CSP_JAX.eta_sample import eta_sample


_FLOOR = float(np.sqrt(np.finfo(np.float32).tiny))


def _check_moments(draw, mean, covariance):
    """For f(z) = m + A z, f(0) gives m and f(e_i) - m gives column i."""
    key = jax.random.PRNGKey(23)

    def evaluate(z):
        with patch.object(jax.random, "normal", return_value=jnp.asarray(z)) as normal:
            result = draw(key)
            normal.assert_called_once_with(key, mean.shape, dtype=jnp.float32)
        assert result.shape == mean.shape and result.dtype == jnp.float32
        return np.asarray(result, dtype=np.float64)

    offset = evaluate(np.zeros(mean.shape, dtype=np.float32))
    np.testing.assert_allclose(offset, mean, rtol=2e-5, atol=2e-6)
    basis = np.eye(mean.size, dtype=np.float32).reshape((-1,) + mean.shape)
    A = np.column_stack([(evaluate(z) - offset).ravel() for z in basis])
    actual = A @ A.T
    np.testing.assert_allclose(actual, covariance, rtol=3e-5, atol=3e-6)
    # Also check small variances that the absolute tolerance could mask.
    std = np.sqrt(np.diag(covariance))
    np.testing.assert_allclose((actual - covariance) / np.outer(std, std), 0, atol=1e-4)


def _check_loading_moments(X, D, eta, sigma2):
    # Work in the unwhitened coordinates. Independence across rows gives
    # zero off-diagonal blocks in the joint covariance.
    p, H = X.shape[1], eta.shape[0]
    d = D if D.ndim == 1 else D[0]
    mean = np.empty((p, H))
    covariance = np.zeros((p, H, p, H))
    for j, s2 in enumerate(np.maximum(sigma2, _FLOOR)):
        precision = np.diag(d**-2) + eta @ eta.T / s2
        mean[j] = np.linalg.solve(precision, eta @ X[:, j] / s2)
        covariance[j, :, j, :] = np.linalg.inv(precision)

    _check_moments(
        lambda key: B_sample(key, X, D, eta, sigma2),
        mean, covariance.reshape(p * H, p * H),
    )


@pytest.mark.parametrize("scale", [1.0, _FLOOR])
def test_loading_joint_conditional(scale):
    # Rescale data and design together to exercise the variance floor
    # with a well-conditioned precision even at the smallest scale.
    rng = np.random.default_rng(42)
    n, p, H = 5, 4, 3
    X = rng.normal(size=(n, p)) * np.sqrt(scale)
    eta = rng.normal(size=(H, n)) * np.sqrt(scale)
    d = np.array([0.11, 0.8, 1.6])
    sigma2 = np.array([0.2, 1.0, 2.5, 4.0]) * scale
    D = d if scale == 1.0 else np.broadcast_to(d, (p, H))
    _check_loading_moments(X, D, eta, sigma2)


@pytest.mark.parametrize(
    "eta,d",
    [
        pytest.param([[1.5, -0.25, 0]], [0.5], id="one-factor"),
        pytest.param(
            [[1, 0.25, -0.5], [-1, 1, 0.75], [0.25, 0.5, -1]],
            [0.5, 1, 2], id="n-equals-H",
        ),
        # The missing right singular direction must retain its prior variance.
        pytest.param(
            [[1, 0], [0, 1], [1, -1]], [0.2, 0.75, 1.5], id="n-below-H",
        ),
        # Singular values (2, 2, 0). Check the law independently of the basis.
        pytest.param(
            [[1, 1, 0, 0], [1, 1, 0, 0], [1, -1, 1, -1]],
            [1, 1, 1], id="rank-deficient-repeated",
        ),
    ],
)
def test_loading_factor_shapes(eta, d):
    eta = np.asarray(eta, dtype=np.float64)
    sigma2 = np.array([0.125, 0.5, 2.0])
    X = np.random.default_rng(543).normal(size=(eta.shape[1], sigma2.size))
    _check_loading_moments(X, np.asarray(d, dtype=np.float64), eta, sigma2)


def test_loading_unequal_scales_and_small_noise():
    eta = np.array([[0.5, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, -1]])
    d = np.array([2.0**-9, 0.5, 8.0])
    sigma2 = np.array([1e-5, 0.2, 3.0])
    X = np.random.default_rng(543).normal(size=(eta.shape[1], sigma2.size))
    _check_loading_moments(X, d, eta, sigma2)


def test_shared_draw_avoids_gram_and_squared_singular_value_overflow():
    # At n = H both the Gram matrix and s**2 would overflow float32.
    # The conditional mean and covariance are nevertheless well scaled.
    eta = np.diag([1e20, 5e19])
    X = np.array([[1e20], [-5e19]])
    _check_loading_moments(X, np.ones(2), eta, np.array([1e38]))


def test_loading_unresolved_direction_keeps_likelihood_information():
    # Falling back to a solve is different from dropping the weak direction.
    # With this noise floor its posterior variance is about .001, not 1.
    _check_loading_moments(np.zeros((2, 1)), np.ones(2),
                           np.diag([1., 1e-8]), np.array([_FLOOR]))


def test_nonfinite_svd_falls_back_with_original_noise():
    key = jax.random.PRNGKey(7)
    X = np.array([[1., 2.], [0., 1.], [-1., 0.]])
    eta = np.array([[1., 0., 1.], [0., 1., 1.]])
    d = np.array([0.25, 2.])
    precision = eta @ eta.T + np.diag(d ** -2)
    z = np.asarray(jax.random.normal(key, (2, 2), dtype=jnp.float32))
    expected = np.linalg.solve(precision, eta @ X).T
    expected += np.linalg.solve(np.linalg.cholesky(precision).T, z.T).T

    # Disable caching so this fault injection does not affect other tests.
    bad_svd = (jnp.eye(3, 2), jnp.ones(2), jnp.full((2, 2), jnp.nan))
    with jax.disable_jit(), patch.object(jnp.linalg, "svd", return_value=bad_svd) as svd:
        actual = B_sample(key, X, d, eta, np.ones(2))
    svd.assert_called_once()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("scale", [1.0, _FLOOR])
def test_score_joint_conditional(scale):
    rng = np.random.default_rng(19)
    n, p, H = 5, 4, 3
    X = rng.normal(size=(n, p)) * np.sqrt(scale)
    B = rng.normal(size=(p, H)) * np.sqrt(scale)
    sigma2 = np.array([0.2, 1.0, 2.5, 4.0]) * scale
    omega_inv = np.diag(1.0 / np.maximum(sigma2, _FLOOR))
    precision = np.eye(H) + B.T @ omega_inv @ B
    mean = np.linalg.solve(precision, B.T @ omega_inv @ X.T)
    # Row-major flattening of the H x n scores puts observations first
    # within each factor. Different observations must remain independent.
    covariance = np.kron(np.linalg.inv(precision), np.eye(n))

    _check_moments(lambda key: eta_sample(key, X, B, sigma2), mean, covariance)
