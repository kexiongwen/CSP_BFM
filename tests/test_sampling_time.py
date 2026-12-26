"""Check synchronized scan timing independently of host/device speed."""

import importlib
from types import SimpleNamespace

import jax
import numpy as np
import pytest


driver = importlib.import_module("CSP_JAX.GS_CSP")


def test_sampling_clock_covers_all_sweeps_and_excludes_transfers(monkeypatch):
    # Only the synchronization call consumes simulated device time.
    elapsed = 0
    pending = 0

    def lower(state, keys, *args, thin):
        def compile_chunk():
            nonlocal elapsed
            elapsed += 10

            def run(state, keys, *args):
                nonlocal pending
                pending = len(keys)
                draws = None
                if thin is not None:
                    count = len(keys) // thin
                    draws = (np.zeros((count, *state.B.shape)),
                             np.ones((count, *state.sigma2.shape)), np.zeros(count))
                return state, True, draws

            return run

        return SimpleNamespace(compile=compile_chunk)

    def synchronize(value):
        nonlocal elapsed, pending
        if isinstance(value, tuple) and len(value) == 2:
            elapsed += 5  # initial state and sweep keys
        elif isinstance(value, tuple) and len(value) == 3:
            elapsed += pending  # one second per sweep
            pending = 0
        return value

    def transfer(value):
        nonlocal elapsed
        assert pending == 0
        elapsed += 100
        return value

    monkeypatch.setattr(driver, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    monkeypatch.setattr(driver, "_run_chunk", SimpleNamespace(lower=lower))
    monkeypatch.setattr(driver, "jax", SimpleNamespace(
        random=jax.random, config=SimpleNamespace(jax_disable_jit=False),
        block_until_ready=synchronize, device_get=transfer,
    ))
    # Three chunks: 2 burn-in sweeps, 4 thinned sweeps, 1 discarded sweep.
    out = driver.GS_CSP(np.eye(3), 2, n_iter=7, burn_in=2, thin=2, seed=5, verbose=False)
    assert out["initialization_sec"] == 5
    assert out["compile_sec"] == 30
    assert out["sampling_sec"] == 7
    assert out["runtime_sec"] == 307


@pytest.mark.parametrize("method", ["official", "ppca"])
def test_scan_reports_finite_times(method):
    X = np.random.default_rng(21).normal(size=(8, 5))
    out = driver.GS_CSP(X, 4, initialization=method, n_iter=7, burn_in=2,
                        thin=2, seed=42, verbose=False)
    for key in ("initialization_sec", "compile_sec", "sampling_sec", "runtime_sec"):
        assert np.isfinite(out[key]) and out[key] >= 0
    assert 0 < out["sampling_sec"] <= out["runtime_sec"]
