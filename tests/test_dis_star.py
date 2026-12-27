"""Paired Dis* calculations and restart checks with fixed draws only."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import jax
import numpy as np
import pytest

from simulation_studies import _runner as runner
from simulation_studies import run_dis_star as dis


def test_block_covariance_equals_average_of_full_draws():
    # Multiple active columns and a short last block exercise both axes of the sum.
    B = (np.arange(137 * 7 * 3).reshape(137, 7, 3) % 29 - 14).astype(np.float32) / 7
    variances = (np.arange(137 * 7).reshape(137, 7) % 11 + 1).astype(np.float32) / 5
    full = [b @ b.T + np.diag(v) for b, v in zip(B.astype(np.float64), variances, strict=True)]
    actual = dis._covariance_mean(B, variances)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, np.mean(full, axis=0), rtol=1e-13, atol=1e-13)


@pytest.fixture
def study(tmp_path, monkeypatch):
    history, output = tmp_path / "results", tmp_path / "out"
    seeds, init_seeds = [13, 17], [23, 29]
    truth = np.diag([3., 4.])
    monkeypatch.delenv("CUSP_MAX_REPS", raising=False)

    def data(seed, B, noise):
        return np.array([[seed, 1.], [2., -seed], [0., 3.]])

    def draws(method, i):
        # Opposite signs give zero mean loadings and nonzero mean BB^T.
        ppca = method == "ppca"
        v = np.array([1.234567, .5] if ppca else [1., .9 + i], dtype=np.float32)
        B = np.zeros((1000, 2, 50), dtype=np.float32)
        B[::2, :, 0], B[1::2, :, 0] = v, -v
        noise = np.array([2., 3.] if ppca else [1., 2.], dtype=np.float32)
        sigma2 = np.tile([noise - .25, noise + .25], (500, 1))
        u = v.astype(np.float64)
        return B, sigma2, np.outer(u, u) + np.diag(noise)

    def info(method, i):
        if method == "ppca":
            return dict(method=method, seed=2026, ppca_q=1, ppca_q_auto=True,
                        numerical_rank=2, initial_active_factors=1)
        return dict(method=method, seed=init_seeds[i], initial_active_factors=49)

    stats = dict.fromkeys(runner.ESS.ESS_SUMMARY_KEYS, 1.)
    for scenario, design in runner._SCENARIOS.items():
        monkeypatch.setattr(design, "N", 3)
        monkeypatch.setattr(design, "P", 2)
        monkeypatch.setattr(design, "N_REPLICATIONS", 2)
        monkeypatch.setattr(design, "load_seeds", lambda: seeds)
        monkeypatch.setattr(design, "load_init_seeds", lambda: init_seeds)
        monkeypatch.setattr(design, "build_truth", lambda: (None, None, truth))
        monkeypatch.setattr(design, "generate_dataset", data)
        for method in ("ppca", "official"):
            config, _ = runner._settings(scenario, method, smoke=False)
            folder = history / f"experiment{scenario}_{config['init_key']}_cusp"
            reps = {}
            for i, seed in enumerate(seeds):
                re = np.linalg.norm(draws(method, i)[2] - truth) / 5
                reps[str(i)] = dict(rep_index=i, seed=seed, init_seed=info(method, i)["seed"],
                                    initialization_info=info(method, i), sampling_sec=1.,
                                    relative_covariance_error=float(re),
                                    ess_zero=stats, ess_nonzero=stats)
            runner.write_json(folder / "checkpoint.json", dict(config, replications=reps))

    def sample(X, **kwargs):
        assert jax.config.jax_default_matmul_precision == "highest"
        assert not jax.config.jax_enable_x64
        method, seed = kwargs["initialization"], kwargs["seed"]
        i = seeds.index(seed)
        np.testing.assert_array_equal(X, data(seed, None, None))
        assert kwargs["init_seed"] == info(method, i)["seed"]
        assert (kwargs["n_iter"], kwargs["burn_in"], kwargs["thin"]) == (20_000, 10_000, 10)
        assert kwargs["theta_inf"] == .002 and kwargs["H"] == 50
        B, sigma2, _ = draws(method, i)
        return dict(B=B, sigma2=sigma2, seed=seed, initialization_method=method,
                    initialization_info=info(method, i))

    sampler = Mock(side_effect=sample)
    monkeypatch.setattr(runner, "GS_CSP", sampler)
    monkeypatch.setattr(runner.ESS, "summarize_replication", Mock(side_effect=AssertionError))
    options = dict(history_dir=history, output_dir=output, scenario=1, allow_cpu=True)
    target = np.array([np.linalg.norm(draws("ppca", i)[2] - draws("official", i)[2]) / 5
                       for i in range(2)])
    return SimpleNamespace(history=history, output=output, folder=output / "experiment1_cusp",
                           sampler=sampler, options=options, target=target)


def test_both_scenarios_and_read_only_history(study):
    s = study
    original = {p: p.read_bytes() for p in s.history.rglob("*.json")}
    args = ["--history-dir", str(s.history), "--output-dir", str(s.output), "--allow-cpu"]
    dis.main([*args, "--check-only"])
    assert not s.output.exists() and not s.sampler.called
    results = dis.main(args)
    assert set(results) == {"experiment1_cusp", "experiment2_cusp"}
    assert [c.kwargs["initialization"] for c in s.sampler.call_args_list] == ["ppca", "official"] * 4
    for name, summary in results.items():
        assert summary["dis_star_mean"] == pytest.approx(s.target.mean(), rel=1e-12)
        assert summary["dis_star_sd"] == pytest.approx(s.target.std(ddof=1), rel=1e-12)
        assert summary["re_mismatches"] == 0
        assert json.loads((s.output / name / "summary.json").read_text()) == summary
        pairs = json.loads((s.output / name / "checkpoint.json").read_text())["replications"]
        np.testing.assert_allclose([r["dis_star"] for r in pairs], s.target, rtol=1e-12)
        assert [(r["seed"], r["init_seed"]) for r in pairs] == [(13, 23), (17, 29)]
    assert {p: p.read_bytes() for p in s.history.rglob("*") if p.is_file()} == original


def test_scenarios_cannot_share_a_checkpoint_directory(study):
    s = study
    s.folder.mkdir(parents=True)
    (s.output / "experiment2_cusp").symlink_to(s.folder, target_is_directory=True)
    with pytest.raises(ValueError, match="same output directory"):
        dis.run(s.history, s.output, allow_cpu=True)
    assert not s.sampler.called and not list(s.folder.iterdir())


def _interrupt_after_ppca(s):
    sample = s.sampler.side_effect

    def interrupt(X, **kwargs):
        if kwargs["initialization"] == "official":
            raise KeyboardInterrupt
        return sample(X, **kwargs)

    s.sampler.side_effect = interrupt
    with pytest.raises(KeyboardInterrupt):
        dis.run(**s.options)
    s.sampler.side_effect = sample
    s.sampler.reset_mock()
    assert (s.folder / "ppca_pending.npz").exists()


def test_resume_each_half_and_rebuild_summary(study, monkeypatch):
    s = study
    _interrupt_after_ppca(s)
    dis.run(**s.options, max_reps=1)
    assert [c.kwargs["initialization"] for c in s.sampler.call_args_list] == ["official"]
    summary = s.folder / "summary.json"
    assert not summary.exists() and not (s.folder / "ppca_pending.npz").exists()
    dis.run(**s.options)
    original = summary.read_bytes()
    dis.run(**s.options, max_reps=1)
    assert summary.read_bytes() == original
    summary.unlink()
    monkeypatch.setattr(jax, "devices", Mock(side_effect=AssertionError("Unneeded GPU access")))
    dis.run(**s.options)
    assert summary.read_bytes() == original and s.sampler.call_count == 3


@pytest.mark.parametrize("fault", ["sigma", "dataset", "environment"])
def test_pending_must_match_the_next_fit(study, monkeypatch, fault):
    s = study
    _interrupt_after_ppca(s)
    path = s.folder / "ppca_pending.npz"
    if fault == "sigma":
        with np.load(path, allow_pickle=False) as saved:
            payload = dict(saved)
        payload["sigma"][0, 0] += 1
        np.savez(path, **payload)
    elif fault == "dataset":
        monkeypatch.setattr(runner.experiment1, "generate_dataset", lambda *args: np.zeros((3, 2)))
    else:
        monkeypatch.setattr(jax, "__version__", "different")
    original = path.read_bytes()
    with pytest.raises(ValueError):
        dis.run(**s.options, check_only=fault == "sigma")
    assert not s.sampler.called and path.read_bytes() == original


def test_pair_committed_before_interruption_is_not_repeated(study, monkeypatch):
    s = study
    save = dis._save_checkpoint

    def interrupt_after_commit(folder, config, environment, pairs):
        save(folder, config, environment, pairs)
        if pairs:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(dis, "_save_checkpoint", interrupt_after_commit)
        with pytest.raises(KeyboardInterrupt):
            dis.run(**s.options)
    pending = s.folder / "ppca_pending.npz"
    assert pending.exists()
    assert dis.run(**s.options, check_only=True) == {"experiment1_cusp": 1}
    assert pending.exists()
    dis.run(**s.options)
    assert not pending.exists()
    assert [call.kwargs["seed"] for call in s.sampler.call_args_list] == [13, 13, 17, 17]


@pytest.mark.parametrize("fault", ["seed", "init_seed", "truth_seed", "thin", "missing", "re"])
def test_preflight_checks_history_beyond_requested_prefix(study, fault):
    s = study
    path = s.history / "experiment2_standard_normal_cusp" / "checkpoint.json"
    data = json.loads(path.read_text())
    if fault == "truth_seed":
        data["truth_seed"] = 99
    elif fault == "thin":
        data["hyperparameters"]["thin"] = 1
    elif fault == "missing":
        del data["replications"]["1"]
    elif fault == "re":
        data["replications"]["1"]["relative_covariance_error"] = float("nan")
    else:
        data["replications"]["1"][fault] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        dis.run(s.history, s.output, max_reps=1, allow_cpu=True)
    assert not s.sampler.called and not s.output.exists()


def test_mismatch_is_reported_and_modified_checkpoint_rejected(study):
    s = study
    with pytest.raises(ValueError):
        dis.run(s.history, s.history, allow_cpu=True)
    assert not s.sampler.called
    path = s.history / "experiment1_ppca_cusp" / "checkpoint.json"
    data = json.loads(path.read_text())
    data["replications"]["0"]["relative_covariance_error"] += .25
    path.write_text(json.dumps(data))
    summary = dis.run(**s.options)["experiment1_cusp"]
    assert summary["re_mismatches"] == 1
    assert summary["max_abs_re_diff"] == pytest.approx(.25)
    path = s.folder / "checkpoint.json"
    data = json.loads(path.read_text())
    data["replications"][0]["dis_star"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        dis.run(**s.options, check_only=True)
