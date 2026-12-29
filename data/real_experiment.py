"""Section 6.2 CUSP on the 50 TCGA-PANCAN holdouts shared with SRSR_GS.

From the project root:
  python data/real_experiment.py --check-only  # verify data, no fits or writes
  python data/real_experiment.py --smoke       # one short pair, separate output
  python data/real_experiment.py               # run or resume the full study
"""

import argparse
import hashlib
import os
from pathlib import Path
import sys

import jax
import numpy as np

DATA_DIR = Path(__file__).resolve().parent
ROOT = DATA_DIR.parent
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

import CSP_JAX
from data import _results as results, preprocess
from data.metrics import chain_metrics, discrepancy
from simulation_studies import ESS
from simulation_studies._checkpoints import write_json


FULL_DIR = DATA_DIR / "results" / "tcga_pancan_centered_50splits_cusp_v1"
SMOKE_DIR = DATA_DIR / "results" / "tcga_pancan_cusp_smoke_v1"
BASE_SEED = 2026


def _seeds(index):
    """Use SRSR_GS stream numbers and the absolute one-based split index."""
    return {
        key: int(np.random.SeedSequence([BASE_SEED, index, stream]).generate_state(1)[0])
        for stream, key in enumerate(("ppca", "standard_normal", "init_seed"))
    }


def _code_hash():
    """Prevent mixing sampler or analysis revisions within a run."""
    package = ROOT / "CSP_JAX"
    studies = ROOT / "simulation_studies"
    if (Path(CSP_JAX.__file__).resolve().parent != package
            or Path(ESS.__file__).resolve().parent != studies
            or Path(results.__file__).resolve().parent != DATA_DIR):
        raise ImportError("Run from the CSP_BFM checkout in a fresh Python process")
    paths = [DATA_DIR / name for name in ("preprocess.py", "metrics.py", "real_experiment.py",
                                          "_results.py")]
    paths += [studies / "ESS.py", studies / "_checkpoints.py"]
    paths += [package / name for name in ("GS_CSP.py", "B_sample.py", "Sigma2_sample.py",
                                          "eta_sample.py", "shrinkage.py", "_ppca.py", "_spectral.py")]
    return results.digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def _settings(fingerprint, smoke):
    model = dict(H=50, alpha=5., a_theta=2., b_theta=2., theta_inf=.00199,
                 a_sigma=1., b_sigma=.3, ppca_q=None, n_iter=200 if smoke else 20_000,
                 burn_in=100 if smoke else 10_000, thin=10)
    return dict(version="tcga-pancan-cusp-v1", smoke=smoke, accession=preprocess.ACCESSION,
                preprocessing=preprocess.PREPROCESSING, expression_scale=preprocess.EXPRESSION_SCALE,
                n_splits=1 if smoke else preprocess.N_SPLITS, input_sha256=fingerprint,
                splits_sha256=preprocess.SPLITS_SHA256, source_sha256=_code_hash(),
                n_train=preprocess.N_TRAIN, n_test=preprocess.N_SAMPLES - preprocess.N_TRAIN,
                p=preprocess.N_SELECTED, discrepancy="frobenius_distance / sqrt(p)",
                model=model, dtype="float32", center=False, inits=results.STARTS,
                ppca_q_rule="min(H - 1, r - 1)", ppca_init_seed=2026,
                base_seed=BASE_SEED, split_seed=preprocess.DEFAULT_SEED,
                seed_rule="SeedSequence([base_seed, split, 0/1/2]) for ppca/standard_normal/init_seed",
                n_keep=(model["n_iter"] - model["burn_in"]) // model["thin"])


def _environment():
    device = jax.devices()[0]
    return dict(platform=device.platform, device=device.device_kind, precision="highest",
                jax=jax.__version__, numpy=np.__version__)


def _fit(split, start, config):
    """Native PPCA uses its own default conditional-draw seed, as in Section 6.1."""
    seeds = split["seeds"]
    method = results.STARTS[start]
    init_seed = config["ppca_init_seed"] if start == "ppca" else seeds["init_seed"]
    with jax.default_matmul_precision("highest"), jax.enable_x64(False):
        out = CSP_JAX.GS_CSP(split["X_train"], **config["model"], initialization=method,
                             seed=seeds[start], init_seed=init_seed, verbose=False)

    B, noise = out["B"], out["sigma2"]
    info = out["initialization_info"]
    if (B.shape != (config["n_keep"], config["p"], config["model"]["H"])
            or noise.shape != B.shape[:2] or B.dtype != np.float32 or noise.dtype != np.float32
            or out["seed"] != seeds[start] or out["initialization_method"] != method
            or info["method"] != method or info["seed"] != init_seed):
        raise ValueError(f"Unexpected sampler output at split {split['split']} ({start})")
    if start == "ppca":
        q = min(config["model"]["H"] - 1, info["numerical_rank"] - 1)
        if not info["ppca_q_auto"] or info["ppca_q"] != q:
            raise ValueError("Expected the native PPCA dimension rule")
        print(f"  PPCA q={q}, rank={info['numerical_rank']}", flush=True)

    metrics, sigma = chain_metrics(B, noise, out["sampling_sec"], split["X_test"])
    results.validate_metrics(metrics, config["n_keep"])
    print(f"  {method}: {len(B)} draws, {B.dtype}, sampling {metrics['sampling_sec']:.3f}s, "
          f"median ESS {metrics['covariance_ess']['median']:.2f}, "
          f"loss {metrics['heldout_covariance_loss']:.5f}", flush=True)
    return metrics, sigma


def _paths(folder, index):
    subdir = folder / f"split_{index:03d}"
    return subdir / "cusp.json", subdir / "cusp_pending.npz"


def _resume(folder, config, splits):
    """Read-only preflight of all files, including any beyond --max-splits."""
    manifest = folder / "manifest.json"
    if not manifest.exists():
        if folder.exists() and any(p.name != ".DS_Store" and p.suffix != ".tmp"
                                   for p in folder.iterdir()):
            raise ValueError(f"Missing manifest in nonempty {folder}. Use another --results-dir.")
        return {}, set(), None

    saved = results.read_json(manifest)
    env = saved.get("environment")
    if not isinstance(env, dict) or saved != dict(config, environment=env):
        raise ValueError(f"Incompatible {manifest}. Use another --results-dir.")
    config.update(environment=env)
    config_id = results.digest(config)
    allowed = {path for s in splits for path in _paths(folder, s["split"])}
    for path in folder.glob("split_*/*"):
        if path.suffix in (".json", ".npz") and path not in allowed:
            raise ValueError(f"Unexpected checkpoint {path}")
    pairs, pending = {}, set()
    for s in splits:
        i = s["split"]
        final, partial = _paths(folder, i)
        key = results.identity(config_id, s)
        if final.exists():
            pairs[i] = results.load_pair(final, key, config["n_keep"])
        elif partial.exists():
            results.load_ppca(partial, key, config["p"], config["n_keep"])
            pending.add(i)
    summary = folder / "summary.json"
    if summary.exists() and results.read_json(summary) != results.summarize(pairs, config):
        raise ValueError(f"Summary disagrees with split records in {folder}")
    return pairs, pending, env


def _run_pair(folder, config, split):
    i = split["split"]
    final, partial = _paths(folder, i)
    key = results.identity(results.digest(config), split)
    print(f"[{i}/{config['n_splits']}] split_seed={split['split_seed']}", flush=True)
    if partial.exists():
        ppca, left = results.load_ppca(partial, key, config["p"], config["n_keep"])
        print("  Resuming after PPCA", flush=True)
    else:
        ppca, left = _fit(split, "ppca", config)
        results.save_ppca(partial, key, ppca, left)
    normal, right = _fit(split, "standard_normal", config)
    dis = discrepancy(left, right)
    pair = results.save_pair(final, key, ppca, normal, dis, config["n_keep"])
    partial.unlink(missing_ok=True)
    print(f"  Dis={dis:.6f}", flush=True)
    return pair


def run(*, source=preprocess.SOURCE, results_dir=None, smoke=False, max_splits=None, check_only=False,
        allow_cpu=False):
    """Verify all inputs, resume complete chains, then summarize only a complete study."""
    n = 1 if smoke else preprocess.N_SPLITS
    limit = n if max_splits is None else max_splits
    if type(limit) is not int or not 1 <= limit <= n:
        raise ValueError(f"--max-splits must be between 1 and {n}")
    folder = Path(results_dir or (SMOKE_DIR if smoke else FULL_DIR)).resolve()
    if (smoke and folder == FULL_DIR.resolve()) or (not smoke and folder == SMOKE_DIR.resolve()):
        raise ValueError("Use separate directories for smoke and full results")

    fingerprint, records, expression = preprocess.load_study(source)
    print(f"Verified all {len(records)} train/test pairs against SRSR_GS (center_only)", flush=True)
    splits = [dict(s, seeds=_seeds(s["split"])) for s in records[:n]]
    config = _settings(fingerprint, smoke)
    pairs, pending, previous = _resume(folder, config, splits)
    completed = 2 * len(pairs) + len(pending)
    print(f"{folder}: {completed}/{2*n} chains saved", flush=True)
    if check_only:
        return dict(verified_splits=len(records), completed_chains=completed)

    todo = [s for s in splits[:limit] if s["split"] not in pairs]
    if todo:
        if jax.config.jax_disable_jit:
            raise RuntimeError("Enable JIT for this study")
        env = _environment()
        if env["platform"] != "gpu" and not (smoke or allow_cpu):
            raise RuntimeError("Use a GPU for full chains, or pass --allow-cpu explicitly")
        if previous is not None and previous != env:
            raise ValueError("Environment changed. Use a different --results-dir.")
        print(f"Sampling on {env}", flush=True)
        if previous is None:
            config.update(environment=env)
            write_json(folder / "manifest.json", config)

    # A crash after committing the pair may leave an obsolete temporary covariance.
    for i in pairs:
        _paths(folder, i)[1].unlink(missing_ok=True)
    for record in todo:
        i = record["split"]
        split = preprocess.reconstruct_split(expression, record)
        pairs[i] = _run_pair(folder, config, split)
        pending.discard(i)
        print(f"Saved {2 * len(pairs) + len(pending)}/{2*n} chains", flush=True)
    if len(pairs) < n:
        print("Partial run. Repeat without --max-splits to finish.")
        return dict(completed_chains=2 * len(pairs) + len(pending))
    summary = results.summarize(pairs, config)
    path = folder / "summary.json"
    if not path.exists():
        write_json(path, summary)
    results.report(summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=os.getenv("CUSP_REAL_SOURCE") or preprocess.SOURCE,
                        help="TCGA-PANCAN HiSeq archive (.tar.gz)")
    parser.add_argument("--results-dir", type=Path, default=os.getenv("CUSP_REAL_RESULTS_DIR") or None,
                        help="Persistent output directory for this run")
    parser.add_argument("--check-only", action="store_true", help="Validate without sampling or writing")
    parser.add_argument("--smoke", action="store_true", help="First split only, 200 sweeps and 10 retained draws")
    parser.add_argument("--max-splits", type=int, help="Limit to the first N splits, including saved pairs")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv("CUSP_ALLOW_CPU") == "1",
                        help="Allow full-length CPU chains")
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
