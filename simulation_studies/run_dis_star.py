"""Backfill Section 6.1 Dis* for the two native CUSP initializations.

Run from the project root. The first command only reads checkpoints.
    python simulation_studies/run_dis_star.py --check-only
    python simulation_studies/run_dis_star.py --scenario 1

Omit --scenario for both scenarios. Keep results/ read-only and reuse the
same --output-dir to resume. Review re_mismatches before using the summary.
"""

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import BadZipFile

import jax
import numpy as np

if "__file__" in globals():
    SIM_DIR = Path(__file__).resolve().parent
else:  # Colab exec -f
    SIM_DIR = Path.cwd().resolve()
    if SIM_DIR.name != "simulation_studies":
        SIM_DIR /= "simulation_studies"
if __name__ == "__main__":
    sys.path.insert(0, str(SIM_DIR.parent))

import CSP_JAX
from simulation_studies import _runner
from simulation_studies._checkpoints import atomic_output, resume, write_json


HISTORY_DIR = SIM_DIR / "results"
OUTPUT_DIR = SIM_DIR / "dis_star_results"
STARTS = ("ppca", "standard_normal")
# Allow for different float64 reduction orders in the original JAX tiles
# and the NumPy block products used here.
RE_ATOL, RE_RTOL = 1e-10, 1e-8


@dataclass
class _Job:
    folder: Path
    config: dict
    limit: int
    pairs: list[dict] = field(default_factory=list)
    environment: dict | None = None
    pending: tuple[int, np.ndarray, str] | None = None

    @property
    def needs_fit(self):
        return len(self.pairs) < self.limit


def _digest(payload):
    data = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _study(history, scenario):
    """Validate both complete seed schedules, even for a partial rerun."""
    package = Path(CSP_JAX.__file__).resolve().parent
    if (package != SIM_DIR.parent / "CSP_JAX"
            or Path(_runner.__file__).resolve().parent != SIM_DIR):
        raise ImportError("Wrong checkout. Start a fresh process in the CSP_BFM project root.")
    design = _runner._SCENARIOS[scenario]
    seeds, init_seeds = design.load_seeds(), design.load_init_seeds()
    models, reference, devices = {}, {}, {}
    for method, (init, _) in _runner._STARTS.items():
        folder = history / f"experiment{scenario}_{init}_cusp"
        path = folder / "checkpoint.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Point --history-dir to the original results.")
        # Validate the saved configuration without requiring a GPU on the
        # machine inspecting the historical T4 runs.
        saved = json.loads(path.read_text(encoding="utf-8"))
        device = saved.get("device") if isinstance(saved, dict) else None
        if (not isinstance(device, dict) or device.get("matmul_precision") != "highest"
                or not all(device.get(k) for k in ("platform", "device_kind", "jax_version"))):
            raise ValueError(f"Invalid historical device settings in {path}")
        devices[init] = device
        expected, models[init] = _runner._settings(scenario, method, smoke=False, device=device)
        starts = init_seeds if method == "official" else [_runner._PPCA_INIT_SEED] * len(seeds)
        records = resume(folder, expected, seeds, starts)
        if len(records) != len(seeds):
            raise ValueError(f"Expected {len(seeds)} completed replications in {path}")
        reference[init] = [records[str(i)]["relative_covariance_error"] for i in range(len(seeds))]

    sources = [SIM_DIR / name for name in
               ("_datasets.py", "_runner.py", f"experiment{scenario}.py", "run_dis_star.py")]
    sources.extend(sorted(package.glob("*.py")))
    return dict(version=1, scenario=scenario, sampler_key="cusp", n=design.N, p=design.P,
                truth_seed=getattr(design, "TRUTH_SEED", None), models=models,
                seeds=seeds, init_seeds=init_seeds, ppca_init_seed=_runner._PPCA_INIT_SEED,
                historical_re=reference, historical_devices=devices, re_atol=RE_ATOL, re_rtol=RE_RTOL,
                source_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest())


def _covariance_mean(B, sigma2):
    """Average BB^T + diag(sigma2) over draws without constructing an S x p x p array."""
    count, p, H = B.shape
    total = np.diag(sigma2.sum(axis=0, dtype=np.float64))
    # Concatenate columns within a block so rows @ rows.T sums the draw-wise
    # Gram matrices. Cast before multiplication, as in the original ESS code.
    chunk = max(1, min(64, (64 * 2**20) // (8 * p * H)))
    for start in range(0, count, chunk):
        block = B[start:start + chunk].transpose(1, 0, 2)
        rows = np.ascontiguousarray(block, dtype=np.float64).reshape(p, -1)
        total += rows @ rows.T
    return total / count


def _fit(config, i, init, X):
    params = config["models"][init]
    seed = config["seeds"][i]
    init_seed = config["ppca_init_seed"] if init == "ppca" else config["init_seeds"][i]
    out = _runner._sample(X, params, seed, init_seed)
    B, sigma2 = out["B"], out["sigma2"]
    count = (params["n_iter"] - params["burn_in"]) // params["thin"]
    if (out["seed"] != seed or out["initialization_method"] != params["initialization"]
            or out["initialization_info"]["seed"] != init_seed
            or B.shape != (count, config["p"], params["H"]) or sigma2.shape != B.shape[:2]
            or B.dtype != np.float32 or sigma2.dtype != np.float32):
        raise ValueError(f"Unexpected CUSP draws for replication {i}, {init}")
    sigma = _covariance_mean(B, sigma2)
    if not np.isfinite(sigma).all():
        raise FloatingPointError(f"Non-finite covariance for replication {i}, {init}")
    return sigma


def _distance(left, right, truth_norm):
    return float(np.linalg.norm(left - right, ord="fro") / truth_norm)


def _compare_re(sigma, truth, truth_norm, reference):
    error = _distance(sigma, truth, truth_norm)
    diff = abs(error - reference)
    return dict(relative_covariance_error=error, historical_re=reference, abs_diff=diff,
                matches=diff <= RE_ATOL + RE_RTOL * reference)


def _summary(config, pairs):
    values = [pair["dis_star"] for pair in pairs]
    checks = [pair[init] for pair in pairs for init in STARTS]
    return dict(scenario=config["scenario"], sampler_key="cusp", n_replications=len(values),
                dis_star_mean=float(np.mean(values)),
                dis_star_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                re_mismatches=sum(not c["matches"] for c in checks),
                max_abs_re_diff=max(c["abs_diff"] for c in checks))


def _save_checkpoint(folder, config, environment, pairs):
    payload = dict(config=config, environment=environment, replications=pairs)
    write_json(folder / "checkpoint.json", dict(payload, checksum=_digest(payload)))


def _save_pending(path, config, index, data_hash, sigma):
    meta = dict(config_id=_digest(config), rep_index=index, data_hash=data_hash,
                sigma_hash=_array_hash(sigma))
    with atomic_output(path) as stream:
        np.savez(stream, metadata=json.dumps(meta), checksum=_digest(meta), sigma=sigma)


def _load_pending(path, config, count):
    try:
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(saved["metadata"].item())
            index = meta["rep_index"]
            sigma = saved["sigma"]
            p = config["p"]
            if (saved["checksum"].item() != _digest(meta) or meta["config_id"] != _digest(config)
                    or type(index) is not int or meta["sigma_hash"] != _array_hash(sigma)
                    or index not in (count - 1, count) or not 0 <= index < len(config["seeds"])
                    or sigma.dtype != np.float64 or sigma.shape != (p, p)
                    or not np.isfinite(sigma).all()):
                raise ValueError("Wrong configuration, index or covariance")
            return index, sigma, meta["data_hash"]
    except (BadZipFile, EOFError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid PPCA checkpoint {path}: {exc}") from exc


def _progress(folder, config, limit):
    job = _Job(folder, config, limit)
    checkpoint = folder / "checkpoint.json"
    if not checkpoint.exists():
        if folder.exists() and any(p.name != ".DS_Store" and p.suffix != ".tmp"
                                   for p in folder.iterdir()):
            raise ValueError(f"Missing {checkpoint} in nonempty directory")
        return job
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    if (not isinstance(state, dict) or state.pop("checksum", None) != _digest(state)
            or state.get("config") != config):
        raise ValueError(f"Incompatible or damaged {checkpoint}. Use another --output-dir.")
    job.environment = state["environment"]
    job.pairs = state["replications"]
    count = len(job.pairs)
    if count > len(config["seeds"]) or any(r["rep_index"] != i for i, r in enumerate(job.pairs)):
        raise ValueError(f"Invalid replication order in {checkpoint}")
    pending = folder / "ppca_pending.npz"
    if pending.exists():
        job.pending = _load_pending(pending, config, count)
    summary = folder / "summary.json"
    if summary.exists():
        saved = json.loads(summary.read_text(encoding="utf-8"))
        if count != len(config["seeds"]) or saved != _summary(config, job.pairs):
            raise ValueError(f"Summary disagrees with {checkpoint}")
    return job


def _run_group(job, environment):
    folder, config, pairs = job.folder, job.config, job.pairs
    design = _runner._SCENARIOS[config["scenario"]]
    pending = folder / "ppca_pending.npz"
    if not (folder / "checkpoint.json").exists():
        _save_checkpoint(folder, config, environment, pairs)
    # The pair may already have been committed before an interruption.
    if job.pending is not None and job.pending[0] < len(pairs):
        pending.unlink()
        job.pending = None

    if job.needs_fit:
        B, omega, truth = design.build_truth()
        truth_norm = float(np.linalg.norm(truth, ord="fro"))
        if not np.isfinite(truth_norm) or truth_norm <= 0:
            raise ValueError("Expected a finite nonzero population covariance")
    for i in range(len(pairs), job.limit):
        seed = config["seeds"][i]
        X = design.generate_dataset(seed, B, omega)
        data_hash = _array_hash(X)
        label = f"[{folder.name}] {i + 1}/{len(config['seeds'])}"
        if job.pending is not None:
            _, ppca, expected_hash = job.pending
            job.pending = None
            if data_hash != expected_hash:
                raise ValueError(f"Regenerated dataset differs from {pending}")
            print(f"{label} resuming after PPCA", flush=True)
        else:
            print(f"{label} ppca", flush=True)
            ppca = _fit(config, i, "ppca", X)
            _save_pending(pending, config, i, data_hash, ppca)

        print(f"{label} standard_normal", flush=True)
        normal = _fit(config, i, "standard_normal", X)
        pair = dict(rep_index=i, seed=seed, init_seed=config["init_seeds"][i],
                    dis_star=_distance(ppca, normal, truth_norm))
        for init, sigma in zip(STARTS, (ppca, normal), strict=True):
            check = _compare_re(sigma, truth, truth_norm, config["historical_re"][init][i])
            pair[init] = check
            if not check["matches"]:
                print(f"{label} WARNING {init} RE differs from history: {check}", flush=True)
        del ppca, normal, sigma
        pairs.append(pair)
        _save_checkpoint(folder, config, environment, pairs)
        pending.unlink()
        print(f"{label} Dis*={pair['dis_star']:.8f}", flush=True)

    if len(pairs) < len(config["seeds"]):
        return dict(n_completed=len(pairs))
    result = _summary(config, pairs)
    if not (folder / "summary.json").exists():
        write_json(folder / "summary.json", result)
    print(f"[{folder.name}] {result}", flush=True)
    return result


def run(history_dir=HISTORY_DIR, output_dir=OUTPUT_DIR, *, scenario=None,
        max_reps=None, check_only=False, allow_cpu=False):
    """Preflight every selected group before starting any fits or writing files."""
    history, output = Path(history_dir).resolve(), Path(output_dir).resolve()
    if scenario is not None and (type(scenario) is not int or scenario not in (1, 2)):
        raise ValueError("Unknown scenario")
    jobs = []
    destinations = set()
    for s in (1, 2) if scenario is None else (scenario,):
        folder = output / f"experiment{s}_cusp"
        destination = folder.resolve()
        if destination.is_relative_to(history) or destination.is_relative_to(HISTORY_DIR.resolve()):
            raise ValueError("--output-dir must be outside the historical results directory")
        if destination in destinations:
            raise ValueError(f"Both scenarios resolve to the same output directory: {destination}")
        destinations.add(destination)
        config = _study(history, s)
        total = len(config["seeds"])
        limit = total if max_reps is None else max_reps
        if type(limit) is not int or not 1 <= limit <= total:
            raise ValueError(f"--max-reps must be between 1 and {total}")
        job = _progress(folder, config, limit)
        pending = job.pending is not None and job.pending[0] == len(job.pairs)
        print(f"[{folder.name}] {total} historical pairs validated, "
              f"{len(job.pairs)} Dis* pairs complete" + (", PPCA saved" if pending else ""),
              flush=True)
        jobs.append(job)
    if check_only:
        return {job.folder.name: len(job.pairs) for job in jobs}

    environment = None
    if any(job.needs_fit for job in jobs):
        if jax.config.jax_disable_jit:
            raise RuntimeError("Unset JAX_DISABLE_JIT to reproduce the original runs.")
        device = _runner._device_info()
        environment = dict(device, numpy_version=np.__version__)
        if environment["platform"] != "gpu" and not allow_cpu:
            raise RuntimeError("Expected GPU. Pass --allow-cpu or set CUSP_ALLOW_CPU=1 to override.")
        for job in jobs:
            if not job.needs_fit:
                continue
            if job.environment is not None and job.environment != environment:
                raise ValueError(f"Environment changed for {job.folder}. Use another --output-dir.")
            if any(original != device for original in job.config["historical_devices"].values()):
                print(f"[{job.folder.name}] WARNING device or JAX version differs from history. "
                      f"Running with {device}. Review RE comparisons.", flush=True)
    return {job.folder.name: _run_group(job, environment) for job in jobs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history-dir", type=Path, default=HISTORY_DIR, help="Read-only results directory")
    parser.add_argument("--output-dir", type=Path, default=os.getenv("CUSP_DIS_STAR_DIR") or OUTPUT_DIR,
                        help="Separate Dis* checkpoints (default: dis_star_results)")
    parser.add_argument("--scenario", type=int, choices=(1, 2))
    parser.add_argument("--max-reps", type=int, default=os.getenv("CUSP_MAX_REPS") or None,
                        help="Process only the first N pairs per scenario, counting cached pairs")
    parser.add_argument("--check-only", action="store_true", help="Validate without fitting or writing")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv("CUSP_ALLOW_CPU") == "1")
    if argv is None and "__file__" not in globals():
        argv = []
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
