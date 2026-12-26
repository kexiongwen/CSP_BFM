"""Time-domain checks of the Section 6.1 covariance diagnostics."""

import numpy as np
import pytest

from simulation_studies import ESS


def _direct_ess(trace):
    """Apply Geyer's pairing and truncation to direct lagged dot products."""
    n = len(trace)
    if n < 4 or np.ptp(trace) == 0:
        return np.nan
    x = trace.astype(np.float64) - np.mean(trace, dtype=np.float64)
    ac = np.correlate(x, x, mode="full")[n - 1:]
    mass, previous = 0.0, np.inf
    for lag in range(0, n - 1, 2):
        pair = (ac[lag] + ac[lag + 1]) / ac[0]
        if pair <= 0:
            break
        previous = min(previous, pair)
        mass += previous
    return n / max(1.0, 2 * mass - 1)


@pytest.mark.parametrize("n", [31, 32, 1000])
def test_trace_ess_matches_direct_lags(n):
    rng = np.random.default_rng(3)
    traces = rng.normal(size=(2, 3, n)).cumsum(axis=-1)
    traces[0, 0] = 0.1
    traces[0, 1] = np.arange(n) % 2  # Negative lag-one correlation caps ESS at n.
    traces[1, 0] = np.sin(np.arange(n) / 2)
    actual = np.asarray(ESS.trace_ess(traces))
    assert actual.dtype == np.float64
    expected = np.apply_along_axis(_direct_ess, -1, traces)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, equal_nan=True)


def test_block_summary_matches_dense_covariances():
    rng = np.random.default_rng(37)
    n, p = 49, 8  # Two full blocks and one partial block at width three.
    B = rng.normal(size=(n, p, 3)).cumsum(axis=0).astype(np.float32)
    B[:, 0] = 0  # Constant off-diagonal traces must be ignored in both groups.
    noise = rng.uniform(0.5, 12.0, (n, p)).astype(np.float32)
    truth = np.eye(p)
    truth[0, 5] = truth[5, 0] = 0.2
    truth[1, 7] = truth[7, 1] = 1e-14  # Exact nonzero, even below common cutoffs.
    truth[4, 5] = truth[5, 4] = -0.3

    result = ESS.summarize_replication(B, noise, truth, block_size=3)
    assert set(result) == {"ess_nonzero", "ess_zero", "relative_covariance_error"}
    cov = np.array([b @ b.T + np.diag(v) for b, v in zip(B.astype(np.float64), noise)])
    error = np.linalg.norm(cov.mean(axis=0) - truth) / np.linalg.norm(truth)
    np.testing.assert_allclose(result["relative_covariance_error"], error, rtol=1e-12)

    i, j = np.triu_indices(p)
    ess = np.apply_along_axis(_direct_ess, 0, cov[:, i, j])
    nonzero = truth[i, j] != 0
    keys = ("min", "q25", "median", "q75", "max", "mean", "sd")
    for name, mask in (("ess_nonzero", nonzero), ("ess_zero", ~nonzero)):
        values = ess[mask & np.isfinite(ess)]
        expected = [*np.percentile(values, [0, 25, 50, 75, 100]), values.mean(), values.std()]
        assert set(result[name]) == set(keys)
        np.testing.assert_allclose([result[name][key] for key in keys], expected, rtol=1e-11)


def test_empty_and_constant_partitions_are_undefined():
    truth = np.eye(2) + 1.0
    result = ESS.summarize_replication(np.ones((8, 2, 1)), np.ones((8, 2)), truth)
    assert result["relative_covariance_error"] == 0.0
    for name in ("ess_nonzero", "ess_zero"):
        assert len(result[name]) == 7
        assert np.isnan(list(result[name].values())).all()
