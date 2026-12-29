"""Section 6.2 scheduling and persistence. No production chains are sampled."""

import json
from unittest.mock import Mock

import jax
import numpy as np
import pytest

from data import real_experiment as study
from data import _results as results
from data.preprocess import SOURCE


def test_formal_design_and_smoke_are_separate():
    full = study._settings("input", False)
    assert full["n_splits"] == 50 and full["n_keep"] == 1000
    assert full["accession"] == "TCGA-PANCAN"
    assert full["version"] == "tcga-pancan-cusp-v1"
    assert full["p"] == 2000 and (full["n_train"], full["n_test"]) == (400, 401)
    assert full["p"] * (full["p"] + 1) // 2 == 2_001_000
    assert full["center"] is False and full["preprocessing"] == "center_only"
    assert full["model"] == dict(H=50, alpha=5., a_theta=2., b_theta=2., theta_inf=.00199,
                                 a_sigma=1., b_sigma=.3, ppca_q=None, n_iter=20_000,
                                 burn_in=10_000, thin=10)
    smoke = study._settings("input", True)
    assert smoke["n_keep"] == 10 and smoke["n_splits"] == 1
    assert smoke["model"] == dict(full["model"], n_iter=200, burn_in=100)
    assert study.SMOKE_DIR != study.FULL_DIR
    with pytest.raises(ValueError, match="separate"):
        study.run(smoke=True, results_dir=study.FULL_DIR)


def test_absolute_seed_streams_match_srsr_gs():
    assert study._seeds(1) == dict(ppca=2351327623, standard_normal=3441769875,
                                   init_seed=4004802994)
    assert study._seeds(50) == dict(ppca=2572727591, standard_normal=920215132,
                                    init_seed=1991810058)


@pytest.fixture
def batch(monkeypatch, tmp_path):
    # The reference contains row/column orders and fingerprints, not chain seeds.
    splits = json.loads(SOURCE.with_name("splits.json").read_text())["splits"]
    matrices = {}

    def reconstruct(X, record):
        i = record["split"]
        matrices[i] = dict(X_train=np.full((5, 3), i), X_test=np.full((2, 3), -i))
        return dict(record, **matrices[i])

    monkeypatch.setattr(study.preprocess, "load_study", lambda path: ("verified", splits, None))
    monkeypatch.setattr(study.preprocess, "reconstruct_split", reconstruct)
    settings = study._settings

    def small(*args):
        return dict(settings(*args), p=3, n_train=5, n_test=2)

    monkeypatch.setattr(study, "_settings", small)
    monkeypatch.setattr(study, "_environment", lambda: dict(platform="gpu", device="mock"))
    sampler = Mock()
    monkeypatch.setattr(study.CSP_JAX, "GS_CSP", sampler)

    def draw(X, **kwargs):
        i = int(X[0, 0])
        assert X is matrices[i]["X_train"]
        assert jax.config.jax_default_matmul_precision == "highest"
        assert not jax.config.jax_enable_x64
        method = kwargs["initialization"]
        seeds = {key: int(np.random.SeedSequence([2026, i, j]).generate_state(1)[0])
                 for j, key in enumerate(("ppca", "standard_normal", "init_seed"))}
        ppca = method == "ppca"
        assert method in ("official", "ppca") and kwargs["ppca_q"] is None
        assert kwargs["init_seed"] == (2026 if ppca else seeds["init_seed"])
        assert kwargs["seed"] == seeds["ppca" if ppca else "standard_normal"]
        n = (kwargs["n_iter"] - kwargs["burn_in"]) // kwargs["thin"]
        info = dict(method=method, seed=kwargs["init_seed"])
        if ppca:
            info.update(ppca_q_auto=True, numerical_rank=3, ppca_q=2)
        return dict(B=np.broadcast_to(np.float32(i), (n, 3, 50)),
                    sigma2=np.ones((n, 3), dtype=np.float32), seed=kwargs["seed"],
                    initialization_method=method, initialization_info=info,
                    sampling_sec=float(i if ppca else 2*i), runtime_sec=99999.)

    def metrics(B, sigma2, seconds, X_test):
        i = int(B[0, 0, 0])
        assert X_test is matrices[i]["X_test"]
        assert np.all(sigma2 == 1)
        v = seconds if len(B) == 1000 else 1.
        ess = dict.fromkeys(results.ESS_SUMMARY_KEYS, v)
        ess["sd"] = 0.
        return dict(covariance_ess=ess, sampling_sec=seconds,
                    heldout_covariance_loss=-seconds), np.eye(3) * seconds

    sampler.side_effect = draw
    monkeypatch.setattr(study, "chain_metrics", metrics)
    return tmp_path / "output", sampler


def test_all_pairs_and_table_cells_after_interruption(batch, monkeypatch):
    folder, sampler = batch
    study.main(["--results-dir", str(folder), "--check-only"])
    assert not folder.exists() and not sampler.called
    # Simulate a stop before the 68th chain, after PPCA for split 34 was saved.
    draw = sampler.side_effect

    def interrupt(X, **kwargs):
        if sampler.call_count == 68:
            raise KeyboardInterrupt
        return draw(X, **kwargs)

    sampler.side_effect = interrupt
    with pytest.raises(KeyboardInterrupt):
        study.run(results_dir=folder)
    partial = folder / "split_034" / "cusp_pending.npz"
    summary = folder / "summary.json"
    assert partial.exists() and not summary.exists()
    assert study.run(results_dir=folder, check_only=True)["completed_chains"] == 67
    assert partial.exists() and sampler.call_count == 68
    sampler.side_effect = draw
    sampler.reset_mock()
    output = study.run(results_dir=folder)
    assert sampler.call_count == 33
    assert sampler.call_args_list[0].kwargs["initialization"] == "official"
    assert not list(folder.rglob("*.npz"))
    assert len(list(folder.glob("split_*/cusp.json"))) == 50
    assert output == json.loads(summary.read_text())
    assert output["n_splits"] == 50 and not output["smoke"]
    table = output["table6_summary"]
    # A = i I and B = 2i I give Dis = i, covering values above the old cap.
    assert table["covariance_discrepancy"]["cusp"]["mean"] == pytest.approx(25.5)
    assert table["covariance_discrepancy"]["cusp"]["sd"] == pytest.approx(
        np.arange(1, 51).std(ddof=1)
    )
    for k, row in enumerate(output["table5_covariance_ess"], start=1):
        init = ("ppca", "standard_normal")[k-1]
        assert row["sampler_key"] == "cusp" and row["init_key"] == init
        time = np.arange(1, 51) * k
        cell = dict(mean=time.mean(), sd=time.std(ddof=1))
        for field in results.ESS_SUMMARY_KEYS:
            assert row[field] == (dict(mean=0., sd=0.) if field == "sd" else cell)
        assert table["runtime_sec"]["cusp"][init] == cell
        assert table["heldout_covariance_loss"]["cusp"][init] == dict(cell, mean=-cell["mean"])

    # Final summary can be reconstructed after moving the results off the GPU.
    summary.unlink()
    monkeypatch.setattr(study, "_environment", Mock(side_effect=AssertionError))
    assert study.run(results_dir=folder, max_splits=2) == output
    assert sampler.call_count == 33 and json.loads(summary.read_text()) == output


def test_legacy_manifest_rejected_before_fitting_or_writing(batch):
    folder, sampler = batch
    folder.mkdir()
    manifest = folder / "manifest.json"
    legacy = dict(study._settings("verified", False), version="gse3494-cusp-v1",
                  environment=study._environment())
    manifest.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="Incompatible"):
        study.run(results_dir=folder)
    assert not sampler.called and json.loads(manifest.read_text()) == legacy


def test_only_requested_unfinished_splits_are_materialized(batch, monkeypatch):
    folder, sampler = batch
    rebuild = Mock(wraps=study.preprocess.reconstruct_split)
    monkeypatch.setattr(study.preprocess, "reconstruct_split", rebuild)
    assert study.run(check_only=True, results_dir=folder)["verified_splits"] == 50
    assert not rebuild.called
    study.run(max_splits=1, results_dir=folder)
    study.run(max_splits=3, results_dir=folder)
    assert [call.args[1]["split"] for call in rebuild.call_args_list] == [1, 2, 3]
    assert sampler.call_count == 6


def test_incompatible_or_out_of_prefix_results_stop_before_fit(batch, monkeypatch):
    folder, sampler = batch
    assert study.run(results_dir=folder, max_splits=2) == {"completed_chains": 4}
    assert not (folder / "summary.json").exists()
    with pytest.raises(ValueError, match="Incompatible"):
        study.run(results_dir=folder, smoke=True)
    with monkeypatch.context() as m:
        m.setattr(study, "_environment", lambda: dict(platform="gpu", device="other"))
        with pytest.raises(ValueError, match="Environment"):
            study.run(results_dir=folder, max_splits=3)
    second = folder / "split_002" / "cusp.json"
    saved = json.loads(second.read_text())
    saved["chains"]["ppca"]["sampling_sec"] += 1
    second.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="cusp.json"):
        study.run(results_dir=folder, max_splits=1)
    assert sampler.call_count == 4


def test_pending_covariance_checksum_and_stale_file(batch):
    folder, sampler = batch
    study.run(results_dir=folder, smoke=True)
    final, pending = study._paths(folder, 1)
    record = json.loads(final.read_text())
    results.save_ppca(pending, record["identity"], record["chains"]["ppca"], np.eye(3))
    study.run(results_dir=folder, smoke=True, check_only=True)
    assert pending.exists()
    study.run(results_dir=folder, smoke=True)
    assert not pending.exists() and sampler.call_count == 2
    results.save_ppca(pending, record["identity"], record["chains"]["ppca"], np.eye(3))
    with np.load(pending, allow_pickle=False) as saved:
        bad = dict(saved)
    bad["sigma_upper"][2] = .5
    np.savez(pending, **bad)
    final.unlink()
    (folder / "summary.json").unlink()
    with pytest.raises(ValueError, match="PPCA checkpoint"):
        study.run(results_dir=folder, smoke=True)
    assert sampler.call_count == 2


def test_cpu_guard_and_short_mode(batch, monkeypatch):
    folder, sampler = batch
    monkeypatch.setattr(study, "_environment", lambda: dict(platform="cpu", device="mock"))
    with pytest.raises(RuntimeError, match="GPU"):
        study.run(results_dir=folder)
    assert not folder.exists() and not sampler.called
    output = study.main(["--smoke", "--results-dir", str(folder)])
    assert output["smoke"] and output["n_splits"] == 1
    assert output["table6_summary"]["covariance_discrepancy"]["cusp"]["sd"] is None
    assert sampler.call_count == 2
