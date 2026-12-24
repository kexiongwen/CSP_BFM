"""Device-side thinning, including chunk boundaries and discarded sweeps."""

import importlib

import jax.numpy as jnp
import numpy as np


driver = importlib.import_module("CSP_JAX.GS_CSP")


def test_thinning_across_chunks_and_incomplete_final_group(capsys):
    # 7 does not divide the 500-sweep chunk target. The last group ends
    # at sweep 516, leaving five updates after the final retained draw.
    X = np.random.default_rng(20).normal(size=(8, 5))
    settings = dict(H=4, seed=42, n_iter=521)
    full = driver.GS_CSP(X, burn_in=0, thin=1, verbose=False, **settings)
    thinned = driver.GS_CSP(X, burn_in=5, thin=7, verbose=True, **settings)
    for name in ("B", "sigma2", "H_star"):
        np.testing.assert_array_equal(thinned[name], full[name][11::7])
    for name in ("eta_last", "D_last", "V_last", "stick_logits_last", "H_star_last"):
        np.testing.assert_array_equal(thinned[name], full[name])
    assert capsys.readouterr().out.rstrip().endswith("sweep 521/521")


def test_chunk_plan_caps_retained_draws_and_allows_large_thin(monkeypatch):
    monkeypatch.setattr(driver, "_CHUNK", 20)
    # Limit each chunk to two draws. Burn-in and the tail need no buffer.
    monkeypatch.setattr(driver, "_CHUNK_BYTES", 2 * 4 * (5 * 4 + 5 + 1))
    assert list(driver._chunk_plan(41, 24, 3, 5, 4)) == [
        (0, 20, None), (20, 24, None), (24, 30, 3),
        (30, 36, 3), (36, 39, 3), (39, 41, None),
    ]
    assert list(driver._chunk_plan(51, 0, 25, 5, 4)) == [
        (0, 25, 25), (25, 50, 25), (50, 51, None),
    ]


def test_scan_emits_only_group_ends_and_flags_transient_nonfinite(monkeypatch):
    # A scripted sweep can recover from a NaN on its very next step.
    # This isolates the cumulative device check from NaN propagation.
    def scripted(state, pair):
        return state._replace(B=jnp.full_like(state.B, pair[0]),
                              sigma2=jnp.full_like(state.sigma2, pair[1]))

    monkeypatch.setattr(driver, "_sweep", scripted)
    state, _ = driver._official_initial_state(np.ones((3, 2)), 2, 11)
    values = jnp.arange(1, 7, dtype=jnp.float32)
    steps = jnp.stack([values, values], axis=1)
    for bad in (steps.at[0, 0].set(jnp.nan), steps.at[4, 1].set(jnp.inf)):
        last, valid, (B, s2, hs) = driver._run_chunk(state, bad, thin=3)
        assert not bool(valid)
        assert B.shape == (2, 2, 2) and s2.shape == (2, 2) and hs.shape == (2,)
        np.testing.assert_array_equal(B[:, 0, 0], [3, 6])
        np.testing.assert_array_equal(s2[:, 0], [3, 6])
        np.testing.assert_array_equal(last.B, 6)
        _, valid, draws = driver._run_chunk(state, bad, thin=None)
        assert not bool(valid) and draws is None
