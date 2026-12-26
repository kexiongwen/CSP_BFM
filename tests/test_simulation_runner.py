"""Section 6.1 study settings, aggregation and interrupted-run checks."""

import json
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from simulation_studies import _runner as runner
from simulation_studies._checkpoints import write_json


@pytest.mark.parametrize("scenario,p", [(1, 1956), (2, 1000)])
@pytest.mark.parametrize("method", ["ppca", "official"])
def test_production_design(scenario, p, method):
    config, params = runner._settings(scenario, method, smoke=False)
    assert (config["n"], config["p"], config["n_kept"]) == (100, p, 1000)
    assert config["hyperparameters"] == dict(**params, center=False, dtype="float32")
    assert config["init_key"] == ("ppca" if method == "ppca" else "standard_normal")
    assert params == dict(
        H=50, alpha=5., a_theta=2., b_theta=2., theta_inf=.002, a_sigma=1., b_sigma=.3,
        initialization=method, ppca_q=None, n_iter=20000, burn_in=10000, thin=10,
    )
    assert params["theta_inf"] <= params["b_theta"] / (params["a_theta"] + p / 2)


def test_replication_averages_use_between_run_sample_sd():
    reps = [
        dict(ess_nonzero=dict.fromkeys(runner.ESS.ESS_SUMMARY_KEYS, x),
             ess_zero=dict.fromkeys(runner.ESS.ESS_SUMMARY_KEYS, 2 * x),
             relative_covariance_error=x / 10, sampling_sec=10 * x)
        for x in [1, 2, 3]
    ]
    summary = runner.average_metrics(reps)
    assert set(summary["ess_nonzero_mean"].values()) == {2.}
    assert set(summary["ess_zero_mean"].values()) == {4.}
    assert summary["relative_covariance_error_mean"] == pytest.approx(.2)
    assert summary["relative_covariance_error_sd"] == pytest.approx(.1)
    assert (summary["sampling_sec_mean"], summary["sampling_sec_sd"]) == (20., 10.)


@pytest.fixture
def small_design(monkeypatch):
    """Use the real runner, sampler and diagnostics with a small matrix."""
    def truth():
        return np.zeros((50, 5)), np.ones(50), np.eye(50)

    def data(seed, B, omega):
        return np.random.default_rng(seed).normal(size=(12, len(omega)))

    design = SimpleNamespace(
        N=12, P=50, N_REPLICATIONS=2,
        load_seeds=lambda: [76, 77], load_init_seeds=lambda: [25, 26],
        build_truth=truth, generate_dataset=data,
    )
    monkeypatch.setitem(runner._SCENARIOS, 1, design)
    return design


@pytest.mark.parametrize("method", ["official", "ppca"])
def test_native_start_and_checkpoint(tmp_path, monkeypatch, small_design, method):
    seen = []
    actual_sampler = runner.GS_CSP

    def sample(X, **kwargs):
        assert jax.config.jax_default_matmul_precision == "highest"
        seen.append(kwargs["seed"])
        result = actual_sampler(X, **kwargs)
        assert result["B"].shape == (8, 50, 50) and result["B"].dtype == np.float32
        assert result["initialization_method"] == method
        # The runner must never mistake the host-inclusive timer for sampling.
        result["runtime_sec"] = -99.
        return result

    monkeypatch.setattr(runner, "GS_CSP", sample)
    first = runner.run(1, method, tmp_path, smoke=True)
    assert first["n_replications"] == 1 and first["smoke"]
    assert first["summary"]["sampling_sec_mean"] > 0
    checkpoint = tmp_path / "checkpoint.json"
    original = json.loads(checkpoint.read_text())["replications"]["0"]
    assert original["init_seed"] == (25 if method == "official" else 2026)
    if method == "ppca":
        assert original["initialization_info"]["ppca_q"] == 11
    assert set(original) == {
        "rep_index", "seed", "init_seed", "initialization_info",
        "ess_zero", "ess_nonzero", "relative_covariance_error", "sampling_sec",
    }
    # Resume with only a checkpoint, as after a crash before the final summary.
    (tmp_path / "summary.json").unlink()
    second = runner.run(1, method, tmp_path, max_reps=2, smoke=True)
    assert second["n_replications"] == 2
    assert second == runner.run(1, method, tmp_path, max_reps=1, smoke=True)
    assert seen == [76, 77]
    assert json.loads(checkpoint.read_text())["replications"]["0"] == original
    assert json.loads((tmp_path / "summary.json").read_text()) == second
    assert set(second["summary"]) == {
        "n_replications", "init_title", "init_method", "sampler_title",
        "ess_nonzero_mean", "ess_zero_mean",
        "relative_covariance_error_mean", "relative_covariance_error_sd",
        "sampling_sec_mean", "sampling_sec_sd",
    }
    # Even the cached tail must match when a later run requests one seed.
    small_design.load_seeds = lambda: [76, 78]
    with pytest.raises(ValueError, match="replication 2"):
        runner.run(1, method, tmp_path, max_reps=1, smoke=True)
    with pytest.raises(ValueError, match="Incompatible"):
        runner.run(1, method, tmp_path, max_reps=1, allow_cpu=True)
    assert seen == [76, 77]


def test_failed_write_preserves_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.json"
    write_json(path, {"replications": {}})
    with pytest.raises(ValueError):
        write_json(path, {"error": float("nan")})
    assert json.loads(path.read_text()) == {"replications": {}}


def test_reject_incompatible_settings(tmp_path):
    config, _ = runner._settings(1, "official", smoke=True)
    path = tmp_path / "checkpoint.json"
    for change in ({"device": {}}, {"init_method": "ppca"}, {"scenario": 2},
                   {"hyperparameters": {"theta_inf": 0.05}}):
        write_json(path, {**config, **change, "replications": {}})
        with pytest.raises(ValueError, match="Incompatible"):
            runner.run(1, "official", tmp_path, smoke=True)
    with jax.disable_jit(), pytest.raises(RuntimeError, match="JIT"):
        runner.run(1, "official", tmp_path, smoke=True)
