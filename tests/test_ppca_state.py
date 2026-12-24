"""Check the PPCA start and its use by the first Gibbs sweep."""

import jax
import numpy as np
import pytest

from CSP_JAX import GS_CSP, make_log_t_constant, z_logits
from CSP_JAX.GS_CSP import _initialization_key, _ppca_initial_state


def _normal(key, shape):
    return np.asarray(jax.random.normal(key, shape, dtype=np.float32), dtype=np.float64)


def test_ppca_initial_state_matches_conditional_draws():
    X = np.random.default_rng(21).normal(size=(8, 5)).astype(np.float32)
    n, p = X.shape
    H, q = 4, 2
    a, b, spike = 2.5, 1.7, 0.03
    state, info = _ppca_initial_state(X, H, 11, q, a, b, spike)
    B, s2, eta, D, logits, Z = map(np.asarray, state)
    assert all(v.dtype == np.float32 for v in (B, s2, eta, D, logits))
    assert Z.dtype == np.int32 and info["seed"] == 11
    np.testing.assert_array_equal(Z, q)
    assert np.count_nonzero(Z > np.arange(H)) == info["initial_active_factors"] == q
    np.testing.assert_array_equal(B[:, q:], 0)
    np.testing.assert_array_equal(s2, info["noise_variance"])
    assert logits.shape == (H - 1,)
    v = 1 / (1 + np.exp(-logits.astype(np.float64)))
    weights = np.r_[v, 1.] * np.cumprod(np.r_[1., 1. - v])
    np.testing.assert_allclose(weights, 1 / H, rtol=1e-6)

    # Reconstruct the conditional scales and Gaussian solve in float64
    # from the independent initialization variates.
    k_theta, k_eta = jax.random.split(_initialization_key(11))
    gamma = np.asarray(jax.random.gamma(k_theta, a + p / 2, (q,), dtype=np.float32))
    B = B.astype(np.float64)
    rate = b + 0.5 * (B[:, :q] ** 2).sum(axis=0)
    np.testing.assert_allclose(D[:q] ** 2, rate / gamma, rtol=1e-6)
    np.testing.assert_allclose(D[q:] ** 2, spike, rtol=1e-6)
    z = _normal(k_eta, (H, n))
    precision = np.eye(H) + B.T @ B / s2[0]
    mean = np.linalg.solve(precision, B.T @ X.T / s2[0])
    noise = np.linalg.solve(np.linalg.cholesky(precision).T, z)
    np.testing.assert_allclose(eta, mean + noise, rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(eta[q:], z[q:])


def test_ppca_seed_only_changes_conditional_draws_at_initialization():
    # In this tied spectrum even the one active loading starts at zero.
    X = np.eye(3, dtype=np.float32)
    first, info = _ppca_initial_state(X, 2, 11, None, 2., 2., 0.05)
    other, _ = _ppca_initial_state(X, 2, 12, None, 2., 2., 0.05)
    assert info["initial_active_factors"] == info["ppca_q"] == 1
    np.testing.assert_array_equal(first.B, 0)
    for field in ("B", "sigma2", "Z", "stick_logits"):
        np.testing.assert_array_equal(getattr(first, field), getattr(other, field))
    assert first.D[0] != other.D[0] and first.D[1] == other.D[1]
    assert not np.array_equal(first.eta, other.eta)
    with pytest.raises(ValueError, match="ppca_q"):
        _ppca_initial_state(X, 2, 11, 2, 2., 2., 0.05)


def test_ppca_first_sweep_uses_initial_scales_scores_and_uniform_weights():
    X = np.random.default_rng(7).normal(size=(8, 5)).astype(np.float32)
    p = X.shape[1]
    H, q = 4, 2
    state, _ = _ppca_initial_state(X, H, 11, q, 2., 2., 0.05)
    out = GS_CSP(X, H, initialization="ppca", ppca_q=q, init_seed=11,
                 seed=42, n_iter=1, burn_in=0, thin=1, verbose=False)
    sweep_key = jax.random.split(jax.random.PRNGKey(42), 2)[0]
    k_B, _, _, k_sh = jax.random.split(sweep_key, 4)
    z = _normal(k_B, (p, H))
    eta = np.asarray(state.eta, dtype=np.float64)
    D = np.asarray(state.D, dtype=np.float64)
    s2 = float(state.sigma2[0])
    # A change of Gaussian square root rotates the noise. For any such
    # root, the squared Mahalanobis distance must equal ||z_j||^2 for
    # the very same key and initial PPCA conditional.
    precision = eta @ eta.T / s2 + np.diag(D ** -2)
    mean = np.linalg.solve(precision, eta @ X / s2).T
    residual = out["B"][0] - mean
    distances = np.sum((residual @ precision) * residual, axis=1)
    np.testing.assert_allclose(distances, np.sum(z**2, axis=1), rtol=2e-5, atol=2e-6)
    assert np.all(np.any(out["B"][0, :, q:] != 0, axis=0))

    # The stored count comes from fresh labels given B_1, never from Z_0.
    logits = z_logits(out["B"][0], state.stick_logits, 2., 2., 0.05,
                      make_log_t_constant(p, 2., 2.), logit_sticks=True)
    labels = jax.random.categorical(jax.random.split(k_sh, 3)[0], logits, axis=1)
    count = np.count_nonzero(np.asarray(labels) > np.arange(H))
    assert out["H_star"][0] == out["H_star_last"] == count
    assert out["initialization_info"]["initial_active_factors"] == q


@pytest.mark.parametrize("seed", [-1, True, 2.5])
def test_ppca_validates_init_seed(seed):
    with pytest.raises(ValueError, match="init_seed"):
        _ppca_initial_state(np.eye(4), 3, seed, None, 2., 2., 0.05)
