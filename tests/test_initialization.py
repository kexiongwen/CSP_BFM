"""Public initialization options and Gibbs sweep bookkeeping."""

import numpy as np
import pytest

from CSP_JAX import GS_CSP, GibbsCSP


@pytest.mark.parametrize("method", ["official", "spectral_varimax", "ppca"])
def test_initialization_thinning_and_final_sweep(method):
    X = np.random.default_rng(21).normal(size=(8, 5))
    config = dict(H=4, init_seed=11, seed=42, n_iter=7, verbose=False)
    full = GS_CSP(X, initialization=method, burn_in=0, thin=1, **config)
    fit = GibbsCSP(initialization=method, burn_in=2, thin=2, **config).fit(X)
    assert full["initialization_method"] == fit.initialization_method_ == method
    assert full["initialization_info"] == fit.initialization_info_
    info = fit.initialization_info_
    assert info["method"] == method and info["seed"] == config["init_seed"]
    if method == "official":
        assert info["initial_active_factors"] == config["H"] - 1
    elif method == "ppca":
        assert info["ppca_q_auto"]
        assert info["initial_active_factors"] == info["ppca_q"] == config["H"] - 1
    else:
        assert "initial_active_factors" not in info
        assert info["initial_rank"] == config["H"]

    # Keep sweeps 4 and 6. Terminal diagnostics must still describe sweep 7.
    for field in ("B", "sigma2", "H_star"):
        np.testing.assert_array_equal(fit.raw_output_[field], full[field][[3, 5]])
    for field in ("D_last", "eta_last", "V_last", "stick_logits_last", "H_star_last"):
        np.testing.assert_array_equal(fit.raw_output_[field], full[field])
    assert full["H_star_last"] == full["H_star"][-1]


def test_default_matches_explicit_official_start():
    X = np.random.default_rng(21).normal(size=(8, 5))
    config = dict(H=4, seed=42, n_iter=7, burn_in=0, thin=1, verbose=False)
    explicit = GS_CSP(X, initialization="official", **config)
    for default in (GS_CSP(X, **config), GibbsCSP(**config).fit(X).raw_output_):
        assert default["initialization_method"] == "official"
        for field in ("B", "sigma2", "H_star"):
            np.testing.assert_array_equal(default[field], explicit[field])


def test_unknown_initialization_is_rejected_by_both_entry_points():
    X = np.ones((3, 2))
    config = dict(H=2, initialization="unknown", n_iter=1, burn_in=0, thin=1)
    with pytest.raises(ValueError, match="initialization"):
        GS_CSP(X, **config)
    with pytest.raises(ValueError, match="initialization"):
        GibbsCSP(**config).fit(X)


@pytest.mark.parametrize("method, q", [
    ("official", 1), ("spectral_varimax", 1),
    ("ppca", 0), ("ppca", -1), ("ppca", 3), ("ppca", True), ("ppca", 1.5),
])
def test_invalid_ppca_q_rejected_by_both_entry_points(method, q):
    # r=3 limits q to 2 even though H-1=3.
    X = np.eye(3)
    config = dict(H=4, initialization=method, ppca_q=q,
                  n_iter=1, burn_in=0, thin=1, verbose=False)
    with pytest.raises(ValueError, match="ppca_q"):
        GS_CSP(X, **config)
    with pytest.raises(ValueError, match="ppca_q"):
        GibbsCSP(**config).fit(X)


def test_manual_ppca_matches_centered_driver_and_preserves_fit_on_failure():
    X = np.random.default_rng(21).normal(size=(8, 5)) + 1e8
    config = dict(H=4, seed=42, init_seed=11, ppca_q=np.int64(2),
                  initialization="ppca", n_iter=7, burn_in=2, thin=2, verbose=False)
    fit = GibbsCSP(**config, center=True).fit(X)
    out = GS_CSP(X - X.mean(axis=0), **config)
    assert fit.initialization_info_ == out["initialization_info"]
    assert fit.initialization_info_["initial_active_factors"] == 2
    assert not fit.initialization_info_["ppca_q_auto"]
    for field in ("B", "sigma2", "H_star", "eta_last", "D_last", "V_last",
                  "stick_logits_last"):
        np.testing.assert_array_equal(fit.raw_output_[field], out[field])
    previous = fit.raw_output_
    with pytest.raises(ValueError, match="rank"):
        fit.fit(np.ones_like(X))
    assert fit.raw_output_ is previous
