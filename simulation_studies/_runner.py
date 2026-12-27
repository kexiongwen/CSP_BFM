"""Shared execution and aggregation for the four CUSP simulation scripts."""

import argparse
import os
from pathlib import Path

import jax
import numpy as np

from CSP_JAX import GS_CSP
from . import ESS, experiment1, experiment2
from ._checkpoints import resume, write_json


_SCENARIOS = {1: experiment1, 2: experiment2}
_STARTS = {"ppca": ("ppca", "PPCA"), "official": ("standard_normal", "Standard normal")}
_RESULTS = Path(__file__).resolve().parent / "results"
_PPCA_INIT_SEED = 2026


def _device_info():
    device = jax.devices()[0]
    return dict(platform=device.platform, device_kind=device.device_kind,
                jax_version=jax.__version__, matmul_precision="highest")


def _settings(scenario, initialization, smoke, *, device=None):
    """Build the same study settings for a new run or a historical device."""
    design = _SCENARIOS[scenario]
    init_key, title = _STARTS[initialization]
    params = dict(
        H=50, alpha=5., a_theta=2., b_theta=2., theta_inf=0.002,
        a_sigma=1., b_sigma=0.3, initialization=initialization, ppca_q=None,
        n_iter=100 if smoke else 20_000, burn_in=20 if smoke else 10_000, thin=10,
    )
    config = dict(
        format_version=1, scenario=scenario, smoke=smoke,
        n=design.N, p=design.P, sampler_key="cusp", sampler_title="CUSP",
        init_key=init_key, init_title=title, init_method=initialization,
        hyperparameters=dict(**params, center=False, dtype="float32"),
        n_kept=(params["n_iter"] - params["burn_in"]) // params["thin"],
        device=_device_info() if device is None else device,
    )
    if scenario == 2:
        config["truth_seed"] = design.TRUTH_SEED
    if initialization == "ppca":
        config.update(ppca_q_rule="min(H - 1, r - 1)", init_seed_source="GibbsCSP default")
    else:
        config["init_seed_source"] = "init_seed.txt"
    return config, params


def average_metrics(records):
    """Average each within-chain ESS statistic, never pool entries across runs."""
    n = len(records)
    if not n:
        raise ValueError("At least one completed replication is required")
    summary = {"n_replications": n}
    for group in ("ess_nonzero", "ess_zero"):
        summary[group + "_mean"] = {
            key: float(np.mean([r[group][key] for r in records]))
            for key in ESS.ESS_SUMMARY_KEYS
        }
    for metric in ("relative_covariance_error", "sampling_sec"):
        values = [r[metric] for r in records]
        summary[metric + "_mean"] = float(np.mean(values))
        summary[metric + "_sd"] = float(np.std(values, ddof=1 if n > 1 else 0))
    return summary


def _print_summary(label, summary):
    print(f"\n{label} | {summary['n_replications']} replications")
    print("Covariance ESS " + "".join(f"{key:>9}" for key in ESS.ESS_SUMMARY_KEYS))
    for group in ("nonzero", "zero"):
        stats = summary[f"ess_{group}_mean"]
        print(f"{group:<15}" + "".join(f"{stats[key]:9.1f}" for key in ESS.ESS_SUMMARY_KEYS))
    print(f"Relative error   {summary['relative_covariance_error_mean']:.4f} "
          f"({summary['relative_covariance_error_sd']:.4f})")
    print(f"Sampling (s)     {summary['sampling_sec_mean']:.2f} "
          f"({summary['sampling_sec_sd']:.2f})", flush=True)


def _sample(X, params, seed, init_seed):
    # GS_CSP accepts uncentered simulations directly. Do not call estimator
    # accessors that construct posterior summaries of individual loadings.
    with jax.default_matmul_precision("highest"), jax.enable_x64(False):
        return GS_CSP(X, **params, seed=seed, init_seed=init_seed, verbose=False)


def _replication(X, truth, params, index, seed, init_seed):
    out = _sample(X, params, seed, init_seed)
    metrics = ESS.summarize_replication(out["B"], out["sigma2"], truth)
    return dict(
        **metrics, sampling_sec=out["sampling_sec"], rep_index=index, seed=out["seed"],
        init_seed=init_seed, initialization_info=out["initialization_info"],
    )


def run(scenario, initialization, results_dir=None, max_reps=None, *, smoke=False, allow_cpu=False):
    """Run a prefix of the shared seed list, resuming all completed replications."""
    design = _SCENARIOS[scenario]
    if max_reps is None:
        max_reps = 1 if smoke else design.N_REPLICATIONS
    if type(max_reps) is not int or not 1 <= max_reps <= design.N_REPLICATIONS:
        raise ValueError(f"max_reps must be between 1 and {design.N_REPLICATIONS}")
    if jax.config.jax_disable_jit:
        raise RuntimeError("Section 6.1 timing requires JIT. Unset JAX_DISABLE_JIT.")
    config, params = _settings(scenario, initialization, smoke)
    device = config["device"]
    if device["platform"] != "gpu" and not (allow_cpu or smoke):
        raise RuntimeError("GPU required for the benchmark. Use --allow-cpu for local checks.")

    seeds = design.load_seeds()
    # Native PPCA seeds the conditional draws with 2026. Only the official
    # standard-normal start uses the study's independent initialization list.
    init_seeds = (design.load_init_seeds() if initialization == "official"
                  else [_PPCA_INIT_SEED] * len(seeds))
    label = f"experiment{scenario}_{config['init_key']}_cusp"
    if results_dir is None:
        results_dir = (_RESULTS / "smoke" if smoke else _RESULTS) / label
    directory = Path(results_dir)
    completed = resume(directory, config, seeds, init_seeds)
    print(f"{label} | {device['device_kind']} | {config['n_kept']} draws | "
          f"{len(completed)} already cached | {directory}", flush=True)
    if len(completed) < max_reps:
        B_true, noise_true, truth = design.build_truth()
        for index in range(len(completed), max_reps):
            X = design.generate_dataset(seeds[index], B_true, noise_true)
            record = _replication(X, truth, params, index, seeds[index], init_seeds[index])
            completed[str(index)] = record
            write_json(directory / "checkpoint.json", dict(**config, replications=completed))
            print(f"[{index + 1}/{max_reps}] seed={seeds[index]} "
                  f"error={record['relative_covariance_error']:.4f} "
                  f"median ESS (nonzero/zero)={record['ess_nonzero']['median']:.1f}/"
                  f"{record['ess_zero']['median']:.1f} sampling={record['sampling_sec']:.2f}s",
                  flush=True)

    # A smaller later limit must not shrink an already completed study.
    summary = average_metrics([completed[str(i)] for i in range(len(completed))])
    for key in ("init_title", "init_method", "sampler_title"):
        summary[key] = config[key]
    payload = dict(**config, n_replications=len(completed), summary=summary)
    write_json(directory / "summary.json", payload)
    _print_summary(label + (" [smoke]" if smoke else ""), summary)
    return payload


def main(scenario, initialization):
    parser = argparse.ArgumentParser(description=f"Section 6.1 CUSP, scenario {scenario}, {initialization}")
    parser.add_argument("--results-dir", type=Path, default=os.getenv("CUSP_RESULTS_DIR") or None,
                        help="Directory for this single scenario and initialization")
    parser.add_argument("--max-reps", type=int, default=os.getenv("CUSP_MAX_REPS") or None,
                        help="Run through this many seeds (1–50), counting cached results")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv("CUSP_ALLOW_CPU") == "1",
                        help="Permit a full-length run without a GPU")
    parser.add_argument("--smoke", action="store_true",
                        help="Check the pipeline with 100 sweeps, 20 burn-in and 8 draws")
    run(scenario, initialization, **vars(parser.parse_args()))
