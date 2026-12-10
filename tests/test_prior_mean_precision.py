"""Regression checks for the CSP prior-mean-precision start."""

import jax
import numpy as np
import pytest

from CSP_JAX import GS_CSP, GibbsCSP, make_log_t_constant, shrinkage
from CSP_JAX.B_sample import B_sample
from CSP_JAX.GS_CSP import _prior_initial_state, _prior_mean_precision_scales


def _expected_scales(H, alpha, a_theta, b_theta, theta_inf):
    # Accumulate expected stick masses directly, including the forced last spike.
    remaining = 1.0
    spike = 0.0
    scales = []
    for _ in range(H - 1):
        spike += remaining / (1.0 + alpha)
        remaining *= alpha / (1.0 + alpha)
        precision = spike / theta_inf + remaining * a_theta / b_theta
        scales.append(precision ** -0.5)
    return np.asarray([*scales, np.sqrt(theta_inf)], dtype=np.float32)


@pytest.mark.parametrize("params", [
    (2, 3.0, 0.75, 2.5, 0.25),
    (50, 5.0, 2.0, 2.0, 0.05),
    # alpha/(1+alpha) rounds to 1, but the spike precision still matters.
    (4, 1e20, 3.0, 2.0, 1e-20),
])
def test_prior_mean_precision_scales(params):
    scales = np.asarray(_prior_mean_precision_scales(*params))
    assert scales.shape == (params[0],)
    assert scales.dtype == np.float32
    np.testing.assert_allclose(scales, _expected_scales(*params), rtol=2e-7)


def test_unrepresentable_spike_variance_is_rejected():
    with pytest.raises(FloatingPointError, match="prior_mean_precision"):
        _prior_mean_precision_scales(3, 5.0, 2.0, 2.0, 1e-50)


def test_first_loading_draw_uses_mean_precision_and_prior_random_streams():
    X = np.array([[1, 2, 0], [-1, 0, 0], [0, -2, 0]], dtype=np.float32)
    params = (3, 2.0, 1.5, 3.0, 0.08)
    args = (X, *params, 1.0, 0.3, 123)
    prior, _ = _prior_initial_state(*args)
    state, _ = _prior_initial_state(*args, method="prior_mean_precision")
    for field in ("eta", "V", "sigma2"):
        np.testing.assert_array_equal(getattr(state, field), getattr(prior, field))
    D = _expected_scales(*params)
    np.testing.assert_allclose(state.D, D, rtol=2e-7)

    kwargs = dict(H=3, alpha=2.0, a_theta=1.5, b_theta=3.0, theta_inf=0.08,
                  initialization="prior_mean_precision", init_seed=123, seed=42,
                  n_iter=1, burn_in=0, thin=1, verbose=False)
    out = GS_CSP(X, **kwargs)
    fit = GibbsCSP(**kwargs).fit(X)
    assert fit.initialization_method_ == out["initialization_method"] == kwargs["initialization"]
    assert "initial_active_factors" not in fit.initialization_info_
    np.testing.assert_array_equal(fit.initialization_info_["initial_column_std"], state.D)
    assert out["H_star_last"] == out["H_star"][0] < kwargs["H"]
    for field in ("B", "sigma2", "H_star"):
        np.testing.assert_array_equal(fit.raw_output_[field], out[field])

    sweep_key = jax.random.split(jax.random.PRNGKey(kwargs["seed"]), 2)[0]
    loading_key, _, _, shrinkage_key = jax.random.split(sweep_key, 4)
    expected = B_sample(loading_key, X, D, prior.eta, prior.sigma2)
    np.testing.assert_allclose(out["B"][0], expected, rtol=1e-5, atol=1e-6)

    # The very first allocation uses the prior stick and the newly sampled B.
    H, alpha, a, b, spike = params
    scales, stick, labels = shrinkage(
        shrinkage_key, out["B"][0], prior.V, alpha, a, b, spike,
        make_log_t_constant(X.shape[1], a, b),
    )
    np.testing.assert_allclose(out["D_last"], scales, rtol=1e-5)
    np.testing.assert_allclose(out["V_last"], stick, rtol=1e-5)
    assert out["H_star_last"] == np.count_nonzero(np.asarray(labels) > np.arange(H))


def test_thinning_preserves_draws_and_terminal_state():
    X = np.random.default_rng(21).normal(size=(8, 5))
    kwargs = dict(H=4, initialization="prior_mean_precision", init_seed=11,
                  seed=42, n_iter=7, verbose=False)
    full = GS_CSP(X, burn_in=0, thin=1, **kwargs)
    thinned = GS_CSP(X, burn_in=2, thin=2, **kwargs)
    for field in ("B", "sigma2", "H_star"):
        np.testing.assert_array_equal(thinned[field], full[field][[3, 5]])
    for field in ("D_last", "eta_last", "V_last", "H_star_last"):
        np.testing.assert_array_equal(thinned[field], full[field])
    assert full["H_star_last"] == full["H_star"][-1]
    np.testing.assert_allclose(full["D_last"][:, -1], np.sqrt(0.05), rtol=2e-7)
