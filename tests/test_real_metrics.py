"""Boundary cases for SHIP diagnostics, paired losses and persisted records."""

import numpy as np
import pytest

from data import _results as results, metrics


def test_dis_counts_both_off_diagonals_and_rejects_bad_matrices():
    a = np.array([[4., 3., 0.], [3., 0., 0.], [0., 0., 0.]])
    b = np.zeros_like(a)
    expected = np.sqrt((4**2 + 2 * 3**2) / 3)
    assert metrics.discrepancy(a, b) == pytest.approx(expected)
    assert metrics.discrepancy(b, a) == pytest.approx(expected)
    assert metrics.discrepancy(5*a, b) == pytest.approx(5 * expected)
    assert metrics.discrepancy(a, a) == 0.
    for invalid in [np.eye(2), a[0], a[:1], a[:0, :0], a * np.nan, np.full_like(a, np.inf)]:
        with pytest.raises(ValueError):
            metrics.discrepancy(a, invalid)


def test_loss_and_baseline_edge_cases():
    X = np.array([[1.], [3.]])
    assert metrics.sample_covariance_loss(X, X) == 0.
    assert metrics.compute_heldout_covariance_loss(X, np.zeros((1, 1))) == 4.
    with pytest.raises(ValueError, match="training"):
        metrics.sample_covariance_loss(X[:1], X)
    for bad in [X[:1], X[:, :0], X[:, 0], X * np.nan, np.ones((3, 2))]:
        with pytest.raises(ValueError):
            metrics.compute_heldout_covariance_loss(bad, np.eye(1))


def test_input_errors_before_ess(monkeypatch):
    monkeypatch.setattr(metrics, "_upper_triangle", lambda *_: pytest.fail("unexpected ESS"))
    B, noise, test = np.ones((8, 2, 3)), np.ones((8, 2)), np.ones((4, 2))
    for loadings, variances, seconds in [
        (B[:3], noise[:3], 1.), (B, noise[:, :1], 1.), (B * np.nan, noise, 1.),
        (B, noise * 0., 1.), (B, noise * np.inf, 1.), (B, noise, -1.), (B, noise, np.nan),
    ]:
        with pytest.raises(ValueError):
            metrics.chain_metrics(loadings, variances, seconds, test)


@pytest.mark.parametrize("ess", [[1., np.nan, 3.], [1., np.inf, 3.],
                                  [1., 0., 3.], [1., 9., 3.]])
def test_invalid_ess_on_varying_traces_is_fatal(monkeypatch, ess):
    B = np.arange(16.).reshape(8, 2, 1)
    rows, cols = np.triu_indices(2)
    monkeypatch.setattr(metrics, "_upper_triangle",
                        lambda *_: (rows, cols, np.ones(3), np.array(ess)))
    with pytest.raises(FloatingPointError, match="ESS"):
        metrics.chain_metrics(B, np.ones((8, 2)), 1., np.ones((4, 2)))


def test_pair_rejects_invalid_values_even_with_matching_checksum(tmp_path):
    path = tmp_path / "cusp.json"
    stats = dict.fromkeys(metrics.ESS_SUMMARY_KEYS, 1.)
    stats["sd"] = 0.
    chain = dict(covariance_ess=stats, constant_covariance_traces=0,
                 heldout_covariance_loss=1., sampling_sec=0.)
    key = {"sampler": "cusp", "split": 1}
    pair = results.save_pair(path, key, chain, chain, dis=3., baseline=3., n_keep=10)
    assert pair["covariance_discrepancy"] == 3.
    for update in [dict(covariance_discrepancy=-1.), dict(sample_covariance_loss=None),
                   dict(sample_covariance_loss=-1.),
                   dict(chains=dict(pair["chains"], ppca=dict(chain, heldout_covariance_loss=-1.))),
                   dict(chains=dict(pair["chains"], ppca=dict(chain, constant_covariance_traces=-1)))]:
        bad = dict(pair, **update)
        results.write_json(path, dict(bad, checksum=results.digest(bad)))
        with pytest.raises(ValueError):
            results.load_pair(path, key, 10)


def test_duplicate_key_and_failed_atomic_write(tmp_path):
    path = tmp_path / "cusp.json"
    path.write_text('{"sampling_sec":1,"sampling_sec":2}')
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Duplicate"):
        results.read_json(path)
    with pytest.raises(ValueError):
        results.write_json(path, {"loss": np.nan})
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
