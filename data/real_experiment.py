"""Section 6.2 SHIP-TREND experiments, paired with SRSR_GS.

The full study uses 50 subsamples of 120 from a 400-person training pool.
The same 591 participants supply the test covariance in every repetition.
Use --check-only to verify inputs and existing checkpoints without fitting.
"""

import argparse
import hashlib
import importlib
import os
from pathlib import Path
import sys

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
ROOT = DATA_DIR.parent
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from data import _results as results, _sampler as sampler, preprocess
from data.metrics import chain_metrics, discrepancy, sample_covariance_loss


NAME = sampler.NAME
BASE_SEED = 2026
RESULTS = DATA_DIR / "results"
FULL_DIR = RESULTS / f"ship_1162_fixed_test_50splits_{NAME}_v2"
SMOKE_DIR = RESULTS / f"ship_1162_fixed_test_smoke_{NAME}_v2"
SINGLE_DIR = RESULTS / f"ship_1162_fixed_test_single_{NAME}_v2"
DEV_DIR = RESULTS / f"ship_1162_development_{NAME}_v2"


def _seeds(index):
    """Use SRSR_GS stream numbers and the absolute one-based split index."""
    return {
        key: int(np.random.SeedSequence([BASE_SEED, index, stream]).generate_state(1)[0])
        for stream, key in enumerate(("ppca", "standard_normal", "init_seed"))
    }


def _code_hash():
    """Exclude generated files, demos and tests from the checkpoint identity."""
    paths = [DATA_DIR / f for f in ("preprocess.py", "metrics.py", "real_experiment.py",
                                    "_sampler.py", "_results.py")]
    paths.append(ROOT / "simulation_studies" / "ESS.py")
    paths.extend((ROOT / sampler.PACKAGE).rglob("*.py"))
    return results.digest({p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in paths})


def load_ship_data(path):
    """Validate a single prepared pilot or formal split before fitting."""
    with np.load(path, allow_pickle=False) as archive:
        required = {"pool", "seed", "preprocessing", "accession", "expression_scale", "probe_ids",
                    "X_train", "X_test", "train_sample_ids", "test_sample_ids", "train_indices", "test_indices"}
        if not required.issubset(archive.files):
            raise ValueError(f"Expected a prepared split in {path}. Use --source for raw panels.")
        data = {k: archive[k] for k in required}
    for key, value in (("preprocessing", preprocess.PREPROCESSING), ("accession", preprocess.ACCESSION),
                       ("expression_scale", preprocess.EXPRESSION_SCALE), ("probe_ids", preprocess.panel_ids())):
        if not np.array_equal(data.get(key), value):
            raise ValueError(f"Unexpected {key} in {path}")
    pool = str(data["pool"])
    if pool not in ("development", "fixed_test"):
        raise ValueError("Unexpected sample pool")
    data["pool"] = pool
    pilot = pool == "development"
    train, test = preprocess.split_indices(int(data["seed"]), development=pilot)
    for key, idx in (("train", train), ("test", test)):
        X = data["X_" + key]
        if X.shape != (len(idx), preprocess.N_PROBES) or X.dtype != np.float64 or not np.isfinite(X).all():
            raise ValueError(f"Invalid {key} split shapes, precision or entries")
        if (key == "train" or not pilot) and not np.allclose(X.mean(0), 0., atol=1e-12):
            raise ValueError(f"Expected centred {key} matrix")
        if (not np.array_equal(data[key + "_indices"], idx)
                or data[key + "_sample_ids"].shape != idx.shape):
            raise ValueError(f"Unexpected {key} indices or sample IDs")
    ids = np.concatenate((data["train_sample_ids"], data["test_sample_ids"]))
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected disjoint samples with distinct IDs")
    return data


def _inputs(source, data_path, split_manifest, split_seed):
    if data_path is not None:
        if any(x is not None for x in (source, split_manifest, split_seed)):
            raise ValueError("--data-path is for a single split. Omit --source, --split-manifest and --split-seed.")
        data = load_ship_data(data_path)
        record = preprocess._split_record(data, 1)
        fingerprint = results.digest([record, data["pool"], *[preprocess.array_hash(data[k])
                                      for k in ("train_sample_ids", "test_sample_ids", "probe_ids")]])
        return fingerprint, [record], data["pool"], lambda record: data, None

    seed = preprocess.DEFAULT_SEED if split_seed is None else split_seed
    if not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit split seed")
    raw = preprocess.read_matrix(preprocess.SOURCE if source is None else source)
    manifest = preprocess.build_manifest(*raw, seed=seed)
    if split_manifest is not None and results.read_json(Path(split_manifest)) != manifest:
        raise ValueError(f"Incompatible split manifest {split_manifest}")
    records = manifest["splits"]
    if len({s["X_test_sha256"] for s in records}) != 1:
        raise ValueError("The test matrix must be identical across training subsets")

    def reconstruct(record):
        return preprocess.reconstruct_split(*raw, record)

    return manifest["input_sha256"], records, manifest["pool"], reconstruct, manifest


def _settings(fingerprint, records, pool, manifest, smoke):
    pilot = pool == "development"
    n_test = len(records[0]["test_indices"])
    model = dict(sampler.MODEL, n_iter=200 if smoke else 20_000,
                 burn_in=100 if smoke else 10_000, thin=10)
    return dict(
        version=f"ship-1162-fixed-test-{NAME}-v2", sampler=NAME, smoke=smoke,
        mode="single" if manifest is None else "repeated", pool=pool,
        accession=preprocess.ACCESSION, preprocessing=preprocess.PREPROCESSING,
        expression_scale=preprocess.EXPRESSION_SCALE, pool_seed=preprocess.POOL_SEED,
        n_splits=1 if smoke else len(records), input_sha256=fingerprint, source_sha256=_code_hash(),
        split_manifest_sha256=None if manifest is None else results.digest(manifest),
        n_train_pool=preprocess.N_TRAIN_POOL, n_train=preprocess.N_TRAIN, n_test=n_test,
        n_unused=0 if pilot else preprocess.N_TRAIN_POOL - preprocess.N_TRAIN,
        test_divisor=n_test - 1, train_divisor=preprocess.N_TRAIN - 1, p=preprocess.N_PROBES,
        discrepancy="frobenius / p", loss="(frobenius_squared - 2 * trace) / p^2",
        baseline="training sample covariance", model=model, dtype="float32",
        diagnostic_dtype="float64", preprocessing_dtype="float64", center=False,
        inits=sampler.STARTS, ppca_q_rule=sampler.PPCA_RULE, ppca_init_seed=sampler.PPCA_INIT_SEED,
        base_seed=BASE_SEED, split_seed=records[0]["split_seed"],
        seed_rule="SeedSequence([base_seed, split, 0/1/2]) for ppca/standard_normal/init_seed",
        n_keep=(model["n_iter"] - model["burn_in"]) // model["thin"])


def _environment():
    import jax
    import jaxlib

    if jax.config.jax_disable_jit:
        raise RuntimeError("Enable JIT for this study")
    for name in (sampler.PACKAGE, "simulation_studies.ESS"):
        path = Path(importlib.import_module(name).__file__).resolve()
        if path.parent != ROOT / name.split(".")[0]:
            raise ImportError(f"Expected {name} from {ROOT}, got {path}")
    device = jax.devices()[0]
    return dict(platform=device.platform, device=device.device_kind, precision="highest",
                prng_impl=jax.config.jax_default_prng_impl,
                jax_random_seed_offset=jax.config.jax_random_seed_offset,
                threefry_partitionable=jax.config.jax_threefry_partitionable,
                jax=jax.__version__, jaxlib=jaxlib.__version__, numpy=np.__version__)


def _fit(split, start, config):
    import jax

    with jax.default_matmul_precision("highest"):
        B, noise, elapsed = sampler.sample(split["X_train"], start, split["seeds"], config["model"])
    if (B.shape != (config["n_keep"], config["p"], sampler.WIDTH)
            or noise.shape != B.shape[:2] or B.dtype != np.float32 or noise.dtype != np.float32):
        raise ValueError(f"Unexpected sampler output at split {split['split']} ({start})")
    metrics, sigma = chain_metrics(B, noise, elapsed, split["X_test"])
    results.validate_metrics(metrics, config["n_keep"])
    print(f"  {start}: {len(B)} draws, {B.dtype}, sampling {elapsed:.3f}s, "
          f"median ESS {metrics['covariance_ess']['median']:.2f}, "
          f"loss {metrics['heldout_covariance_loss']:.7f}", flush=True)
    return metrics, sigma


def _paths(folder, index):
    subdir = folder / f"split_{index:03d}"
    return subdir / f"{NAME}.json", subdir / f"{NAME}_pending.npz"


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
    baseline = sample_covariance_loss(split["X_train"], split["X_test"])
    pair = results.save_pair(final, key, ppca, normal, dis, baseline, config["n_keep"])
    partial.unlink(missing_ok=True)
    print(f"  Dis={dis:.6f}", flush=True)
    return pair


def run(*, source=None, results_dir=None, smoke=False, max_splits=None, check_only=False,
        allow_cpu=False, data_path=None, split_manifest=None, split_seed=None):
    """Check all split hashes and existing results before sampling any missing chains."""
    fingerprint, records, pool, load, manifest = _inputs(source, data_path, split_manifest, split_seed)
    config = _settings(fingerprint, records, pool, manifest, smoke)
    n = config["n_splits"]
    limit = n if max_splits is None else max_splits
    if type(limit) is not int or not 1 <= limit <= n:
        raise ValueError(f"--max-splits must be between 1 and {n}")
    default = DEV_DIR if pool == "development" else SINGLE_DIR if data_path is not None else FULL_DIR
    if smoke:
        default = SMOKE_DIR if default == FULL_DIR else default.with_name(default.name + "_smoke")
    folder = Path(results_dir or default).resolve()
    if folder != default.resolve() and folder in (FULL_DIR, SMOKE_DIR, SINGLE_DIR, DEV_DIR):
        raise ValueError("Use separate directories for pilot, smoke, single and full results")
    saved = folder / "splits.json"
    if saved.exists() and results.read_json(saved) != manifest:
        raise ValueError(f"Incompatible split manifest {saved}")
    splits = [dict(record, seeds=_seeds(record["split"])) for record in records[:n]]
    pairs, pending, previous = _resume(folder, config, splits)
    completed = 2 * len(pairs) + len(pending)
    print(f"Verified {len(records)} {pool} split(s), n_train={config['n_train']}, "
          f"n_test={config['n_test']}, p={config['p']}. {completed}/{2*n} chains saved.", flush=True)
    if check_only:
        return dict(verified_splits=len(records), completed_chains=completed,
                    input_sha256=fingerprint, pool=pool)

    todo = [s for s in splits[:limit] if s["split"] not in pairs]
    if todo:
        env = _environment()
        if env["platform"] != "gpu" and not (smoke or allow_cpu or sampler.CPU_DEFAULT):
            raise RuntimeError("Use a GPU for full chains, or pass --allow-cpu explicitly")
        if previous is not None and previous != env:
            raise ValueError("Environment changed. Use a different --results-dir.")
        print(f"Sampling on {env}", flush=True)
        if previous is None:
            config.update(environment=env)
            results.write_json(folder / "manifest.json", config)
    if manifest is not None and not saved.exists():
        results.write_json(saved, manifest)
    # A crash after committing a pair may leave its partial checkpoint behind.
    for i in pairs:
        _paths(folder, i)[1].unlink(missing_ok=True)
    for record in todo:
        i = record["split"]
        split = dict(load(records[i - 1]), **record)
        pairs[i] = _run_pair(folder, config, split)
        pending.discard(i)
        print(f"Saved {2 * len(pairs) + len(pending)}/{2*n} chains", flush=True)
    if len(pairs) < n:
        return dict(completed_chains=2 * len(pairs) + len(pending))
    summary = results.summarize(pairs, config)
    path = folder / "summary.json"
    if not path.exists():
        results.write_json(path, summary)
    results.report(summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    prefix = NAME.upper()
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path, default=os.getenv(prefix + "_REAL_SOURCE") or None,
                        help="Original GSE36382 series matrix (.txt.gz) or SHIP-1162.npz")
    inputs.add_argument("--data-path", type=Path, help="One prepared pilot or fixed-test split")
    parser.add_argument("--split-manifest", type=Path, help="Verify all splits against SRSR_GS splits.json")
    parser.add_argument("--split-seed", type=int, help="First training subset seed (default 2025)")
    parser.add_argument("--results-dir", type=Path, default=os.getenv(prefix + "_REAL_RESULTS_DIR") or None,
                        help="Persistent output directory for this run")
    parser.add_argument("--check-only", action="store_true", help="Validate without sampling or writing")
    parser.add_argument("--smoke", action="store_true", help="One pair, 200 sweeps per chain, 10 retained draws")
    parser.add_argument("--max-splits", type=int, help="Limit to the first N splits, including saved pairs")
    parser.add_argument("--allow-cpu", action="store_true", default=os.getenv(prefix + "_ALLOW_CPU") == "1",
                        help="Allow full-length CPU chains (default for IBP)")
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
