"""Regression checks against the shared Section 6.1 designs and seed order."""

from hashlib import sha256

import numpy as np
import pytest

from simulation_studies import _datasets, experiment1, experiment2


def test_replication_order():
    # Hash normalized numbers, independent of checkout line endings.
    for read, expected in [
        (_datasets.load_seeds, "228b3730762d04ed5b94f01b0647f03caaf837d496831b29b680168835434b16"),
        (_datasets.load_init_seeds, "3f3f9087a8b5b033a527f4bfb527fe410a81f736725cf93e50635e1ebdcb8399"),
    ]:
        data = "".join(f"{s}\n" for s in read()).encode("ascii")
        assert sha256(data).hexdigest() == expected


def test_invalid_seed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(_datasets, "_SEED_DIR", tmp_path)
    path = tmp_path / "seed.txt"
    path.write_text("1\n" * 50)
    with pytest.raises(ValueError, match="distinct"):
        _datasets.load_seeds()
    path.write_text("\n".join(map(str, range(50))))
    (tmp_path / "init_seed.txt").write_text(path.read_text())
    with pytest.raises(ValueError, match="disjoint"):
        _datasets.load_init_seeds()


@pytest.mark.parametrize("scenario,p,nonzeros,first,last", [
    (experiment1, 1956, 588986, 0.0729617982689434, -0.48397523886132426),
    (experiment2, 1000, 235814, 0.037849952955984506, -0.08971417997213349),
])
def test_shared_design_and_observations(scenario, p, nonzeros, first, last):
    # SRSR_GS 5f42109. Probe the last replication first to check direct restart.
    B, omega, sigma = scenario.build_truth()
    assert B.shape == (p, 5) and omega.shape == (p,)
    assert B.dtype == omega.dtype == sigma.dtype == np.float64
    assert np.count_nonzero(np.triu(sigma)) == nonzeros
    np.testing.assert_allclose(np.diag(sigma), (B**2).sum(axis=1) + omega)
    seeds = scenario.load_seeds()
    assert len(seeds) == len(scenario.load_init_seeds()) == 50
    final_X = scenario.generate_dataset(seeds[-1], B, omega)
    X = scenario.generate_dataset(seeds[0], B, omega)
    assert X.shape == final_X.shape == (100, p)
    assert X.dtype == final_X.dtype == np.float64
    np.testing.assert_allclose([X[0, 0], final_X[-1, 999]], [first, last], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(X, scenario.generate_dataset(seeds[0], B, omega))
