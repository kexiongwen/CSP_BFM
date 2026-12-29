"""Independent checks of Section 6.2 metrics using fixed draws only."""

import json

import numpy as np
import pytest

from data import _results as results
from data.metrics import chain_metrics, discrepancy
from simulation_studies import ESS
from simulation_studies.run_dis_star import _covariance_mean


def _ess(trace):
    """Direct paired lags with a running minimum and positive truncation."""
    centered = trace - trace.mean()
    n = len(centered)
    ac = np.array([centered[:n-k] @ centered[k:] for k in range(n)])
    pairs = (ac[:n // 2 * 2] / ac[0]).reshape(-1, 2).sum(axis=1)
    total = np.minimum.accumulate(pairs).clip(min=0).sum()
    return n / max(1, 2 * total - 1)


def test_chain_metrics_against_dense_draws_and_test_covariance():
    rng = np.random.default_rng(192)
    n, p = 31, 7
    B = rng.normal(size=(n, p, 3)).cumsum(axis=0).astype(np.float32)
    sigma2 = rng.uniform(.1, 8., size=(n, p)).astype(np.float32)
    test = rng.normal(size=(8, p)) + np.arange(p) * 10
    metrics, estimate = chain_metrics(B, sigma2, 1.75, test)
    assert set(metrics) == {"sampling_sec", "heldout_covariance_loss", "covariance_ess"}
    assert metrics["sampling_sec"] == 1.75

    draws = np.array([b @ b.T + np.diag(s) for b, s in zip(B.astype(float), sigma2)])
    expected = draws.mean(axis=0)
    assert estimate.dtype == np.float64
    np.testing.assert_allclose(estimate, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(estimate, _covariance_mean(B, sigma2), rtol=1e-12, atol=1e-12)
    test_cov = np.cov(test, rowvar=False, ddof=1)
    loss = (np.linalg.norm(expected, "fro")**2 - 2 * np.trace(expected @ test_cov)) / p
    assert metrics["heldout_covariance_loss"] == pytest.approx(loss, rel=1e-12)

    ess = [_ess(draws[:, i, j]) for i in range(p) for j in range(i, p)]
    stats = [*np.percentile(ess, [0, 25, 50, 75, 100]), np.mean(ess), np.std(ess)]
    keys = ("min", "q25", "median", "q75", "max", "mean", "sd")
    for mean, summary in ((estimate, metrics["covariance_ess"]),
                          ESS.summarize_chain(B, sigma2, block_size=3)):
        # The second call has a partially padded final tile.
        np.testing.assert_allclose(mean, expected, rtol=1e-12, atol=1e-12)
        assert set(summary) == set(keys)
        np.testing.assert_allclose([summary[k] for k in keys], stats, rtol=1e-11)


def test_loss_can_be_negative_and_is_invariant_to_test_offsets():
    B = np.zeros((6, 1, 2), dtype=np.float32)
    sigma2 = np.array([.5, 1.5] * 3, dtype=np.float32)[:, None]
    for offset in (0., 123.):
        test = np.array([[-1.], [1.]]) + offset
        metrics, _ = chain_metrics(B, sigma2, 0., test)
        assert metrics["heldout_covariance_loss"] == pytest.approx(-3.)
        assert metrics["covariance_ess"]["mean"] == pytest.approx(6.)


def test_invalid_trace_cannot_silently_drop_an_entry():
    B = np.zeros((8, 2, 1), dtype=np.float32)
    sigma2 = np.arange(1, 17, dtype=np.float32).reshape(8, 2)
    test = np.ones((3, 2))
    with pytest.raises(FloatingPointError, match="ESS for 2 of 3"):
        chain_metrics(B, sigma2, 1., test)
    with pytest.raises(ValueError, match="four"):
        chain_metrics(B[:3], sigma2[:3], 1., test)
    with pytest.raises(ValueError, match="positive"):
        chain_metrics(B, -sigma2, 1., test)
    with pytest.raises(ValueError, match="X_test"):
        chain_metrics(B, sigma2, 1., test[:, :1])
    with pytest.raises(ValueError, match="sampling_sec"):
        chain_metrics(B, sigma2, np.nan, test)


def test_discrepancy_counts_both_off_diagonal_entries_and_scales_linearly():
    a = np.diag([3., 2., 4.])
    b = np.array([[7., 3., 0.], [3., 2., 0.], [0., 0., 4.]])
    target = np.sqrt((4**2 + 2 * 3**2) / 3)
    assert target > 2
    assert discrepancy(a, b) == pytest.approx(target)
    assert discrepancy(b, a) == pytest.approx(target)
    assert discrepancy(5*a, 5*b) == pytest.approx(5 * target)
    assert discrepancy(a, a) == 0


def test_discrepancy_rejects_invalid_estimates():
    a = np.eye(2)
    with pytest.raises(ValueError):
        discrepancy(a, np.eye(3))
    with pytest.raises(ValueError):
        discrepancy(a[0], a[0])
    with pytest.raises(ValueError):
        discrepancy(a[:1], a[:1])
    with pytest.raises(ValueError):
        discrepancy(a[:0, :0], a[:0, :0])
    with pytest.raises(ValueError):
        discrepancy(a, a * np.nan)
    with pytest.raises(ValueError):
        discrepancy(np.full_like(a, np.inf), a)
    with np.errstate(over="ignore"), pytest.raises(FloatingPointError):
        discrepancy(np.full_like(a, np.finfo(float).max), a)


def test_pair_checkpoint_preserves_large_dis_and_rejects_invalid_updates(tmp_path):
    path = tmp_path / "cusp.json"
    key = dict(split=1)
    ess = dict.fromkeys(results.ESS_SUMMARY_KEYS, 4.)
    ess["sd"] = 0.
    metrics = dict(covariance_ess=ess, heldout_covariance_loss=-1., sampling_sec=0.)
    dis = discrepancy(5 * np.eye(4), np.eye(4))
    pair = results.save_pair(path, key, metrics, metrics, dis, n_keep=8)
    assert pair["covariance_discrepancy"] == 4.
    saved = path.read_bytes()
    for invalid in (-1., np.nan, np.inf, False, "3"):
        with pytest.raises(ValueError, match="checkpoint"):
            results.save_pair(path, key, metrics, metrics, invalid, n_keep=8)
    with pytest.raises(ValueError, match="sampling time"):
        results.save_pair(path, key, metrics, dict(metrics, sampling_sec=-1.), dis, n_keep=8)
    assert path.read_bytes() == saved
    assert results.load_pair(path, key, n_keep=8) == pair

    # A matching checksum does not make a negative discrepancy valid.
    pair["covariance_discrepancy"] = -1.
    path.write_text(json.dumps(dict(pair, checksum=results.digest(pair))))
    with pytest.raises(ValueError, match="checkpoint"):
        results.load_pair(path, key, n_keep=8)
