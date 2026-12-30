"""CUSP-specific checks for the SHIP runner. No Gibbs sweeps are executed."""

from unittest.mock import Mock

import jax
import numpy as np
import pytest

import CSP_JAX
from data import _results as results, real_experiment as study
from data.test_ship import tiny


def test_absolute_seed_streams():
    assert study._seeds(1) == dict(ppca=2351327623, standard_normal=3441769875,
                                   init_seed=4004802994)
    assert study._seeds(50) == dict(ppca=2572727591, standard_normal=920215132,
                                    init_seed=1991810058)


@pytest.fixture
def batch(tiny, monkeypatch, tmp_path):
    source, _ = tiny
    args = dict(source=source, results_dir=tmp_path / "out")
    monkeypatch.setattr(study, "_environment", lambda: dict(platform="gpu", device="mock"))

    def draw(X, **kwargs):
        assert jax.config.jax_default_matmul_precision == "highest"
        assert not jax.config.jax_enable_x64
        assert X.dtype == np.float64 and X.shape == (6, 4)
        method = kwargs["initialization"]
        info = dict(method=method, seed=kwargs["init_seed"])
        if method == "ppca":
            info.update(ppca_q_auto=True, numerical_rank=3, ppca_q=2)
        n = (kwargs["n_iter"] - kwargs["burn_in"]) // kwargs["thin"]
        return dict(B=np.ones((n, 4, 50), dtype=np.float32),
                    sigma2=np.ones((n, 4), dtype=np.float32), seed=kwargs["seed"],
                    initialization_method=method, initialization_info=info,
                    sampling_sec=1.5 if method == "ppca" else 2.5, runtime_sec=999.)

    def metrics(B, noise, seconds, X_test):
        assert X_test.shape == (12, 4)
        ess = dict.fromkeys(results.ESS_SUMMARY_KEYS, float(len(B)))
        ess["sd"] = 0.
        return dict(covariance_ess=ess, constant_covariance_traces=0,
                    sampling_sec=seconds, heldout_covariance_loss=-seconds), np.eye(4) * seconds

    sampler = Mock(side_effect=draw)
    monkeypatch.setattr(CSP_JAX, "GS_CSP", sampler)
    monkeypatch.setattr(study, "chain_metrics", metrics)
    return args, sampler


def test_native_starts_and_timing(batch, monkeypatch):
    args, sampler = batch
    with jax.enable_x64(True):
        summary = study.run(**args)
        assert jax.config.jax_enable_x64
    assert sampler.call_count == 6
    for i in range(1, 4):
        a, b = sampler.call_args_list[2*i-2:2*i]
        assert a.args[0] is b.args[0]
        seeds = study._seeds(i)
        model = dict(H=50, alpha=5., a_theta=2., b_theta=2., theta_inf=.002,
                     a_sigma=1., b_sigma=.3, ppca_q=None, verbose=False,
                     n_iter=20_000, burn_in=10_000, thin=10)
        assert a.kwargs == dict(model, initialization="ppca", seed=seeds["ppca"], init_seed=2026)
        assert b.kwargs == dict(model, initialization="official", seed=seeds["standard_normal"],
                                init_seed=seeds["init_seed"])
    assert summary["table6_summary"]["runtime_sec"]["cusp"] == {
        "ppca": dict(mean=1.5, sd=0.), "standard_normal": dict(mean=2.5, sd=0.)}
    # Rebuild a missing summary on another machine without querying a GPU.
    path = args["results_dir"] / "summary.json"
    path.unlink()
    monkeypatch.setattr(study, "_environment", Mock(side_effect=AssertionError))
    assert study.run(**args, max_splits=1) == results.read_json(path) == summary
    assert sampler.call_count == 6


@pytest.mark.parametrize("field, message", [
    ("seed", "initialization or seed"), ("initialization_method", "initialization or seed"),
    ("ppca_q", "PPCA dimension"), ("ppca_q_auto", "PPCA dimension"),
    ("B", "sampler output"), ("sigma2", "sampler output"),
])
def test_reject_bad_native_output(batch, field, message):
    args, sampler = batch
    draw = sampler.side_effect

    def bad_draw(*a, **kw):
        out = draw(*a, **kw)
        if field in ("B", "sigma2"):
            out[field] = out[field].astype(np.float64)
        elif field.startswith("ppca_"):
            out["initialization_info"][field] = 0
        else:
            out[field] = None
        return out

    sampler.side_effect = bad_draw
    with pytest.raises(ValueError, match=message):
        study.run(**args, smoke=True)
    assert sampler.call_count == 1
    assert not any(p.exists() for p in study._paths(args["results_dir"], 1))


def test_cpu_guard_and_short_mode_isolation(batch, monkeypatch):
    args, sampler = batch
    monkeypatch.setattr(study, "_environment", lambda: dict(platform="cpu", device="mock"))
    with pytest.raises(RuntimeError, match="GPU"):
        study.run(**args)
    assert not args["results_dir"].exists() and not sampler.called
    summary = study.run(**args, smoke=True)
    assert summary["smoke"] and summary["n_splits"] == 1
    assert summary["table6_summary"]["covariance_discrepancy"]["cusp"]["sd"] is None
    for call in sampler.call_args_list:
        assert [call.kwargs[k] for k in ("n_iter", "burn_in", "thin")] == [200, 100, 10]
    with pytest.raises(ValueError, match="Incompatible"):
        study.run(**args, allow_cpu=True)
    with pytest.raises(ValueError, match="separate"):
        study.run(source=args["source"], results_dir=study.FULL_DIR, smoke=True)
    assert sampler.call_count == 2


def test_changed_environment_and_out_of_prefix_tampering(batch, monkeypatch):
    args, sampler = batch
    assert study.run(**args, max_splits=2) == {"completed_chains": 4}
    assert not (args["results_dir"] / "summary.json").exists()
    with monkeypatch.context() as m:
        m.setattr(study, "_environment", lambda: dict(platform="gpu", device="other"))
        with pytest.raises(ValueError, match="Environment"):
            study.run(**args)
    path, _ = study._paths(args["results_dir"], 2)
    record = results.read_json(path)
    record["chains"]["ppca"]["sampling_sec"] += 1.
    results.write_json(path, record)
    with pytest.raises(ValueError, match="cusp.json"):
        study.run(**args, max_splits=1)
    assert sampler.call_count == 4


def test_pending_checksum_and_stale_checkpoint_cleanup(batch):
    args, sampler = batch
    study.run(**args, max_splits=1)
    final, pending = study._paths(args["results_dir"], 1)
    record = results.read_json(final)
    ppca = record["chains"]["ppca"]
    results.save_ppca(pending, record["identity"], ppca, np.eye(4))
    study.run(**args, check_only=True)
    assert pending.exists()
    study.run(**args, max_splits=1)
    assert not pending.exists()

    results.save_ppca(pending, record["identity"], ppca, np.eye(4))
    with np.load(pending, allow_pickle=False) as saved:
        bad = dict(saved)
    bad["sigma_upper"][2] = .5
    np.savez(pending, **bad)
    final.unlink()
    with pytest.raises(ValueError, match="PPCA checkpoint"):
        study.run(**args)
    assert sampler.call_count == 2


def test_reject_legacy_manifest_before_writing_or_sampling(batch):
    args, sampler = batch
    folder = args["results_dir"]
    path = folder / "manifest.json"
    fingerprint, records, pool, _, manifest = study._inputs(args["source"], None, None, None)
    legacy = study._settings(fingerprint, records, pool, manifest, smoke=False)
    legacy.update(version="legacy-cusp-v1", environment=study._environment())
    results.write_json(path, legacy)
    with pytest.raises(ValueError, match="Incompatible"):
        study.run(**args)
    assert not sampler.called and results.read_json(path) == legacy
    assert list(folder.iterdir()) == [path]
