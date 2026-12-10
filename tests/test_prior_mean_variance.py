"""Regression checks for CSP initialization at the marginal mean variance."""

import jax
import numpy as np
import pytest

from CSP_JAX import GS_CSP, GibbsCSP, make_log_t_constant, shrinkage
from CSP_JAX.B_sample import B_sample
from CSP_JAX.GS_CSP import _prior_initial_state, _prior_mean_variance_scales


def _expected_scales(H, alpha, a, b, spike):
    # Accumulate expected stick masses, assigning all residual mass to label H.
    remaining, cumulative = 1.0, 0.0
    variances = []
    for _ in range(H - 1):
        cumulative += remaining / (1.0 + alpha)
        remaining *= alpha / (1.0 + alpha)
        variances.append(cumulative * spike + remaining * b / (a - 1.0))
    return np.sqrt(np.asarray([*variances, spike], dtype=np.float32))


@pytest.mark.parametrize("params", [
    (2, 3.0, 1.25, 0.5, 0.25),
    (50, 5.0, 2.0, 2.0, 0.05),
    # A tiny spike probability can still contribute materially to the mean.
    (4, 1e20, 3.0, 2.0, 1e20),
])
def test_mean_variance_uses_truncated_stick_masses(params):
    scales = np.asarray(_prior_mean_variance_scales(*params))
    assert scales.dtype == np.float32
    np.testing.assert_allclose(scales, _expected_scales(*params), rtol=2e-7)


@pytest.mark.parametrize("a_theta", [0.75, 1.0])
def test_mean_variance_requires_finite_slab_mean(a_theta):
    X = np.zeros((3, 3), dtype=np.float32)
    kwargs = dict(H=3, a_theta=a_theta, initialization="prior_mean_variance",
                  n_iter=1, burn_in=0, thin=1, verbose=False)
    with pytest.raises(ValueError, match="a_theta"):
        GS_CSP(X, **kwargs)
    with pytest.raises(ValueError, match="a_theta"):
        GibbsCSP(**kwargs).fit(X)


def test_mean_variance_rejects_float32_overflow():
    # The hyperparameters fit in float32, but the first variance does not.
    with pytest.raises(FloatingPointError, match="prior_mean_variance"):
        _prior_mean_variance_scales(3, 5.0, 1.01, 1e38, 0.05)


def test_mean_variance_and_mean_sticks_enter_first_sweep():
    X = np.array([[1, 2, 0], [-1, 0, 0], [0, -2, 0]], dtype=np.float32)
    H, alpha, a, b, spike = params = (3, 2.0, 1.5, 3.0, 0.08)
    args = (X, *params, 1.0, 0.3, 123)
    prior, _ = _prior_initial_state(*args)
    state, _ = _prior_initial_state(*args, method="prior_mean_variance")
    np.testing.assert_array_equal(state.eta, prior.eta)
    np.testing.assert_array_equal(state.sigma2, prior.sigma2)
    D = _expected_scales(*params)
    V = np.array([1 / 3, 1 / 3, 0], dtype=np.float32)
    np.testing.assert_allclose(state.D, D, rtol=2e-7)
    np.testing.assert_array_equal(state.V, V)
    other, _ = _prior_initial_state(*args[:-1], 456, method="prior_mean_variance")
    for field in ("D", "V"):
        np.testing.assert_array_equal(getattr(state, field), getattr(other, field))
    assert not np.array_equal(state.eta, other.eta)
    assert not np.array_equal(state.sigma2, other.sigma2)

    fit = GibbsCSP(H=H, alpha=alpha, a_theta=a, b_theta=b, theta_inf=spike,
                   initialization="prior_mean_variance", init_seed=123, seed=42,
                   n_iter=1, burn_in=0, thin=1, verbose=False).fit(X)
    assert fit.initialization_method_ == "prior_mean_variance"
    assert "initial_active_factors" not in fit.initialization_info_
    np.testing.assert_array_equal(fit.initialization_info_["initial_column_std"], state.D)

    sweep_key = jax.random.split(jax.random.PRNGKey(42), 2)[0]
    loading_key, _, _, shrinkage_key = jax.random.split(sweep_key, 4)
    B = B_sample(loading_key, X, D, prior.eta, prior.sigma2)
    np.testing.assert_allclose(fit.B_samples_[0], B, rtol=1e-5, atol=1e-6)
    scales, sticks, labels = shrinkage(
        shrinkage_key, fit.B_samples_[0], V, alpha, a, b, spike,
        make_log_t_constant(X.shape[1], a, b),
    )
    np.testing.assert_allclose(fit.raw_output_["D_last"], scales, rtol=1e-5)
    np.testing.assert_allclose(fit.raw_output_["V_last"], sticks, rtol=1e-5)
    assert fit.H_star_samples_[0] == np.count_nonzero(np.asarray(labels) > np.arange(H))
