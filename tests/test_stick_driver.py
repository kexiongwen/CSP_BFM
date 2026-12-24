"""Logit stick state at initialization and at the last completed sweep."""

import jax
import numpy as np
import pytest

from CSP_JAX import GS_CSP
from CSP_JAX.GS_CSP import _initial_stick_logits, _official_initial_state


@pytest.mark.parametrize("alpha", [1e-39, 1e39])
def test_alpha_outside_float32_log_gamma_range(alpha):
    with pytest.raises(ValueError, match="alpha.*float32"):
        GS_CSP(np.eye(3), 2, alpha=alpha, n_iter=1, burn_in=0, thin=1)


def _sigmoid64(logits):
    return np.exp(-np.logaddexp(0., -np.asarray(logits, dtype=np.float64)))


def _log_gamma_ratio(key, a, b):
    ka, kb = jax.random.split(key)
    x = jax.random.loggamma(ka, np.asarray(a, np.float32), dtype=np.float32)
    y = jax.random.loggamma(kb, np.asarray(b, np.float32), dtype=np.float32)
    return np.asarray(x, np.float64) - np.asarray(y, np.float64)


@pytest.mark.parametrize("H", [2, 17])
def test_official_stick_allocates_uniform_mass_including_remainder(H):
    state, _ = _official_initial_state(np.ones((3, 2)), H, init_seed=11)
    assert state.stick_logits.shape == (H - 1,)
    assert state.stick_logits.dtype == np.float32
    v = _sigmoid64(state.stick_logits)
    weights = np.r_[v, 1.] * np.cumprod(np.r_[1., 1. - v])
    np.testing.assert_allclose(weights, 1 / H, rtol=1e-6)


@pytest.mark.parametrize("alpha", [1e-9, 1e12])
def test_spectral_initial_stick_uses_prior_log_gamma_ratio(alpha):
    key = jax.random.PRNGKey(7)
    logits = _initial_stick_logits(key, 4, alpha)
    expected = _log_gamma_ratio(key, np.ones(3), np.full(3, alpha))
    assert logits.shape == (3,) and logits.dtype == np.float32
    assert np.isfinite(logits).all()
    np.testing.assert_allclose(logits, expected, rtol=2e-6)


@pytest.mark.parametrize("method, alpha, label", [
    ("official", 1e12, 3),
    ("ppca", 1e12, 3),
    ("spectral_varimax", 1e-9, 0),
])
def test_unclipped_stick_after_unretained_final_sweep(method, alpha, label):
    X = np.random.default_rng(21).normal(size=(8, 5))
    H, seed, n_iter = 4, 42, 7
    out = GS_CSP(X, H, initialization=method, alpha=alpha, init_seed=11,
                 seed=seed, n_iter=n_iter, burn_in=2, thin=2, verbose=False)
    logits, v = out["stick_logits_last"], out["V_last"]
    assert logits.shape == (H - 1,) and logits.dtype == np.float32
    assert v.shape == (H,) and v.dtype == np.float32 and v[-1] == 0
    assert np.isfinite(logits).all()
    np.testing.assert_allclose(v[:-1], _sigmoid64(logits), rtol=2e-6, atol=0)
    if label == 0:
        np.testing.assert_array_equal(v[:-1], 1.)
    else:
        assert np.all((v[:-1] > 0) & (v[:-1] < np.finfo(np.float32).eps))

    # For these seeds extreme concentrations put all labels on one atom
    # by sweep 4. Replay the posterior draw at sweep 7, not retained sweep 6.
    np.testing.assert_array_equal(out["H_star"], [label, label])
    assert out["H_star_last"] == label
    last_key = jax.random.split(jax.random.PRNGKey(seed), n_iter + 1)[n_iter - 1]
    key_sh = jax.random.split(last_key, 4)[3]
    key_v = jax.random.split(key_sh, 3)[1]
    levels = np.arange(H - 1)
    a = 1 + H * (levels == label)
    b = alpha + H * (levels < label)
    np.testing.assert_allclose(logits, _log_gamma_ratio(key_v, a, b), rtol=2e-6)
