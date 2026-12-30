"""Section 6.2 regression checks. Uses synthetic arrays only, without running MCMC."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import real_experiment as re

from data import metrics, preprocess as prep


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    for key, value in dict(N_SERIES=22, N_TRAIN_POOL=10, N_TEST=12,
                           N_TRAIN=6, N_PROBES=4, N_SPLITS=3).items():
        monkeypatch.setattr(prep, key, value)
    ids = np.array(["p3", "p1", "p4", "p2"])
    monkeypatch.setattr(prep, "panel_ids", lambda: ids)
    X = np.random.default_rng(204).normal(size=(22, 4))
    X[:, 0] = 8.  # Even a constant probe must not be replaced.
    X[:, 1] *= 4.
    path = tmp_path / "series.txt.gz"
    with gzip.open(path, "wt") as f:
        print("!series_matrix_table_begin", file=f)
        print('"ID_REF"', *[f'"GSM{i}"' for i in range(len(X))], sep="\t", file=f)
        for j in [3, 0, 2, 1]:
            print(f'"{ids[j]}"', *X[:, j], sep="\t", file=f)
        print("!series_matrix_table_end", file=f)
    monkeypatch.setattr(prep, "SERIES_SHA256", sha256(path.read_bytes()).hexdigest())
    return path, X


def test_formal_design():
    assert (prep.N_SERIES, prep.N_TRAIN_POOL, prep.N_TRAIN, prep.N_TEST) == (991, 400, 120, 591)
    assert (prep.N_PROBES, prep.N_SPLITS, prep.DEFAULT_SEED) == (1162, 50, 2025)
    order = np.random.default_rng(2025).permutation(991)
    np.testing.assert_array_equal(prep.pool_indices(True), order[:400])
    np.testing.assert_array_equal(prep.pool_indices(), order)
    subsets = set()
    for seed in range(2025, 2075):
        a, b = prep.split_indices(seed)
        np.testing.assert_array_equal(a, np.random.default_rng(seed).permutation(400)[:120])
        np.testing.assert_array_equal(order[b], order[400:])
        subsets.add(frozenset(a))
    assert len(subsets) == 50
    assert len(set(prep.panel_ids())) == 1162
    assert prep.N_PROBES * (prep.N_PROBES + 1) // 2 == 675703


def test_pools_fixed_order_and_no_test_leakage(tiny, tmp_path):
    path, X = tiny
    for dev in [False, True]:
        idx = prep.pool_indices(dev)
        raw = prep.read_matrix(path, development=dev)
        np.testing.assert_array_equal(raw[0], X[idx])
        np.testing.assert_array_equal(raw[1], [f"GSM{i}" for i in idx])
    raw = prep.read_matrix(path)
    split = prep.preprocess(*raw)
    a, b = split["train_indices"], split["test_indices"]
    np.testing.assert_array_equal(a, np.random.default_rng(2025).permutation(10)[:6])
    np.testing.assert_array_equal(b, np.arange(10, 22))
    centre = raw[0][a].mean(0)
    np.testing.assert_allclose(split["X_train"], raw[0][a] - centre)
    np.testing.assert_allclose(split["X_test"], raw[0][b] - raw[0][b].mean(0))
    other = prep.preprocess(*raw, seed=2026)
    assert not np.array_equal(other["train_indices"], a)
    for key in ("X_test", "test_indices", "test_sample_ids"):
        np.testing.assert_array_equal(other[key], split[key])
    changed = raw[0].copy()
    changed[np.setdiff1d(np.arange(10), a)] += 1000
    unused = prep.preprocess(changed, *raw[1:])
    for key in ("train_mean", "X_train", "X_test"):
        np.testing.assert_array_equal(unused[key], split[key])
    changed[b] *= 123
    np.testing.assert_array_equal(prep.preprocess(changed, *raw[1:])["X_train"], split["X_train"])
    np.savez(tmp_path / "split.npz", **split)
    assert re.load_ship_data(tmp_path / "split.npz")["X_test"].shape == (12, 4)
    np.savez(tmp_path / "bad.npz", **dict(split, test_indices=b[::-1]))
    with pytest.raises(ValueError, match="indices"):
        re.load_ship_data(tmp_path / "bad.npz")


def test_panel_offset_and_pool_validation(tiny, tmp_path):
    raw = prep.read_matrix(tiny[0])
    order = np.random.default_rng(2025).permutation(22)
    offset = raw[0][:10].mean(0)
    pack = tmp_path / "panel.npz"
    fields = dict(train_indices=order[:10], probe_ids=raw[2], X_train=raw[0][:10]-offset)
    np.savez(pack, **fields)
    np.testing.assert_array_equal(prep.read_matrix(pack, development=True)[0], fields["X_train"])
    with pytest.raises(ValueError, match="test pool"):
        prep.read_matrix(pack)
    fields.update(train_mean=offset, train_sample_ids=raw[1][:10], test_indices=order[10:],
                  test_sample_ids=raw[1][10:], X_test=raw[0][10:]-offset)
    np.savez(pack, **fields)
    X, ids, probes = prep.read_matrix(pack)
    np.testing.assert_allclose(X, raw[0], atol=1e-14)
    np.testing.assert_array_equal(ids, raw[1])
    np.testing.assert_array_equal(probes, raw[2])
    for key in ("train_indices", "test_indices"):
        np.savez(pack, **dict(fields, **{key: fields[key][::-1]}))
        with pytest.raises(ValueError, match="pool"):
            prep.read_matrix(pack)
    np.savez(pack, **dict(fields, test_sample_ids=ids[:12]))
    with pytest.raises(ValueError, match="sample IDs"):
        prep.read_matrix(pack)


def test_dis_and_loss():
    rng = np.random.default_rng(111)
    X, Y = rng.normal(size=(12, 7)), rng.normal(size=(9, 7))+8
    Z = Y - Y.mean(axis=0)
    A, B = np.cov(X.T), Z.T @ Z / (len(Y) - 1)
    expected = np.sum((A - B)**2) / X.shape[1]
    assert metrics.discrepancy(A, B) == pytest.approx(np.sqrt(expected))
    assert metrics.compute_heldout_covariance_loss(Y, A) == pytest.approx(expected)
    assert metrics.sample_covariance_loss(X, Y) == pytest.approx(expected)
    assert metrics.sample_covariance_loss(X, Y+100) == pytest.approx(expected)


@pytest.mark.parametrize("p", [1, 2, 7])
def test_identity_difference_has_unit_dis_and_loss(p):
    test = np.full((3, p), 8.)
    zero = np.zeros((p, p))
    assert metrics.compute_heldout_covariance_loss(test, zero) == 0.
    assert metrics.compute_heldout_covariance_loss(test, np.eye(p)) == 1.
    assert metrics.discrepancy(np.eye(p), zero) == pytest.approx(1.)


def test_development_archive(tiny, tmp_path):
    path, _ = tiny
    raw = prep.read_matrix(path, development=True)
    d = prep.preprocess(*raw, seed=2026, development=True)
    np.savez(tmp_path / "dev.npz", **d)
    assert re.load_ship_data(tmp_path / "dev.npz")["pool"] == "development"
    np.savez(tmp_path / "bad.npz", **dict(d, pool="fixed_test"))
    with pytest.raises(ValueError, match="split shapes"):
        re.load_ship_data(tmp_path / "bad.npz")
    np.savez(tmp_path / "bad.npz", **dict(d, probe_ids=raw[2][::-1]))
    with pytest.raises(ValueError, match="probe_ids"):
        re.load_ship_data(tmp_path / "bad.npz")


def test_read_only_and_manifest(tiny, tmp_path, monkeypatch):
    source, _ = tiny
    root = tmp_path / "check"
    path = tmp_path / "splits.json"
    manifest = prep.build_manifest(*prep.read_matrix(source))
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(re, "_environment", lambda: pytest.fail("No sampling in --check-only"))
    report = re.run(source=source, split_manifest=path, results_dir=root, check_only=True)
    assert report["verified_splits"] == 3 and not root.exists()
    assert len({s["X_test_sha256"] for s in manifest["splits"]}) == 1
    manifest["splits"][-1]["test_indices"].reverse()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible split manifest"):
        re.run(source=source, split_manifest=path, results_dir=root, max_splits=1, check_only=True)
    assert not root.exists()


def test_reject_previous_metric_definitions(tiny, tmp_path):
    source, _ = tiny
    root = tmp_path / "old"
    fingerprint, records, pool, _, manifest = re._inputs(source, None, None, None)
    config = re._settings(fingerprint, records, pool, manifest, smoke=False)
    config.update(version=f"ship-1162-fixed-test-{re.NAME}-v2", environment={},
                  discrepancy="frobenius / p", loss="(frobenius_squared - 2 * trace) / p^2")
    re.results.write_json(root / "manifest.json", config)
    with pytest.raises(ValueError, match="Incompatible.*manifest.json"):
        re.run(source=source, results_dir=root, check_only=True)


def test_paired_resume_and_baseline(tiny, tmp_path, monkeypatch):
    source, _ = tiny
    root = tmp_path / "batch"
    calls = []
    raw = prep.read_matrix(source)

    def fake_fit(data, start, cfg):
        i = data["split"]
        expected = prep.preprocess(*raw, seed=2024 + i)
        for k in ("X_train", "X_test"):
            np.testing.assert_array_equal(data[k], expected[k])
        assert cfg["model"]["n_iter"] == 20000 and cfg["model"]["burn_in"] == 10000
        assert cfg["model"]["thin"] == 10 and cfg["n_keep"] == 1000
        assert cfg["dtype"] == "float32" and cfg["diagnostic_dtype"] == "float64"
        assert not cfg["center"]
        assert data["seeds"] == {name: int(np.random.SeedSequence([2026, i, j]).generate_state(1)[0])
                                 for j, name in enumerate(("ppca", "standard_normal", "init_seed"))}
        calls.append((i, start))
        if len(calls) == 2:
            raise InterruptedError
        A = np.eye(4) * (1 if start == "ppca" else 2)
        stats = dict.fromkeys(metrics.ESS_SUMMARY_KEYS, 1.)
        stats["sd"] = 0.
        return dict(constant_covariance_traces=1, covariance_ess=stats,
                    heldout_covariance_loss=metrics.compute_heldout_covariance_loss(data["X_test"], A),
                    sampling_sec=float(i)), A

    monkeypatch.setattr(re, "_fit", fake_fit)
    monkeypatch.setattr(re, "_environment", lambda: dict(platform="gpu", device="mock"))
    with pytest.raises(InterruptedError):
        re.run(source=source, results_dir=root, max_splits=1)
    assert re.run(source=source, results_dir=root, check_only=True)["completed_chains"] == 1
    assert re.run(source=source, results_dir=root, max_splits=1)["completed_chains"] == 2
    summary = re.run(source=source, results_dir=root)
    assert re.run(source=source, results_dir=root) == summary
    assert len(calls) == 7 and calls.count((1, "ppca")) == 1
    cfg = json.loads((root / "manifest.json").read_text())
    assert (cfg["n_train_pool"], cfg["n_train"], cfg["n_unused"], cfg["n_test"]) == (10, 6, 4, 12)
    assert cfg["train_divisor"] == 5 and cfg["test_divisor"] == 11
    assert summary["table5_covariance_ess"][0]["constant_fraction"]["mean"] == pytest.approx(.1)
    t = summary["table6_summary"]
    assert t["covariance_discrepancy"][re.NAME]["mean"] == pytest.approx(1.)
    baseline, S = [], np.cov(raw[0][prep.N_TRAIN_POOL:].T)
    for i in range(3):
        data = prep.preprocess(*raw, seed=2025+i)
        A = np.cov(data["X_train"].T)
        baseline.append(np.sum((A - S)**2) / 4)
    assert t["sample_covariance_loss"] == pytest.approx(dict(mean=np.mean(baseline), sd=np.std(baseline, ddof=1)))
    # The test covariance and each synthetic estimate are fixed across splits.
    for start, scale in (("ppca", 1.), ("standard_normal", 2.)):
        loss = np.sum((scale * np.eye(4) - S)**2) / 4
        assert t["heldout_covariance_loss"][re.NAME][start]["mean"] == pytest.approx(loss)
        diffs = loss - np.asarray(baseline)
        assert t["loss_minus_sample_covariance"][re.NAME][start] == pytest.approx(
            dict(mean=np.mean(diffs), sd=np.std(diffs, ddof=1)))
    saved = root / "splits.json"
    manifest = json.loads(saved.read_text())
    manifest["splits"][-1]["X_test_sha256"] = "corrupted"
    saved.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible split manifest"):
        re.run(source=source, results_dir=root, max_splits=1)


def test_drawwise_covariance_and_ess():
    # More than 64 columns exercises the final partial block and its diagonal.
    rng = np.random.default_rng(12)
    B = rng.normal(size=(32, 67, 3)).astype(np.float32)
    B[:, 0] = 0.
    sigma = rng.uniform(.1, 1., size=B.shape[:2]).astype(np.float32)
    Y = rng.normal(size=(13, 67))
    vals, A = metrics.chain_metrics(B, sigma, 10., Y)
    draws = np.array([b @ b.T + np.diag(s) for b, s in zip(B.astype(float), sigma)])
    S = np.cov(Y.T)
    assert A.dtype == np.float64
    np.testing.assert_allclose(A, draws.mean(0), atol=2e-14)
    assert vals["constant_covariance_traces"] == 66
    assert vals["heldout_covariance_loss"] == pytest.approx(np.sum((A - S)**2) / A.shape[0])
    expected = []
    i, j = np.triu_indices(67)
    for v in draws[:, i, j].T:
        if np.ptp(v) == 0:
            continue
        u = v - v.mean()
        ac = np.correlate(u, u, mode="full")[len(v)-1:]
        paired = np.minimum.accumulate(ac[::2]+ac[1::2])
        expected.append(len(v)/max(1., 2*np.maximum(paired, 0).sum()/ac[0]-1))
    stats = [*np.quantile(expected, [0, .25, .5, .75, 1]), np.mean(expected), np.std(expected)]
    np.testing.assert_allclose(list(vals["covariance_ess"].values()), stats, rtol=2e-12)


def test_synthetic_driver_settings():
    from data import _sampler as s
    assert s.STARTS["ppca"] == "ppca"
    assert re.BASE_SEED == 2026
    cfg = re._settings("mock", [dict(test_indices=range(591), split_seed=2025)], "fixed_test", {}, False)
    assert (cfg["train_divisor"], cfg["test_divisor"], cfg["n_unused"]) == (119, 590, 280)
    assert cfg["version"] == f"ship-1162-fixed-test-{s.NAME}-v3"
    assert cfg["discrepancy"] == "frobenius / sqrt(p)"
    assert cfg["loss"] == "||A - S_test||_F^2 / p"
    assert cfg["ppca_q_rule"] == s.PPCA_RULE
    assert s.STARTS["standard_normal"] == "official" and s.PPCA_INIT_SEED == 2026
    assert s.MODEL == dict(H=50, alpha=5., a_theta=2., b_theta=2., theta_inf=.002,
                           a_sigma=1., b_sigma=.3, ppca_q=None)
