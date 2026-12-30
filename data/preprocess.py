"""Prepare the fixed SHIP-TREND panel for Section 6.2 using only NumPy.

The original permutation defines a 400-person training pool and a fixed
591-person test set. Only the training subset changes across repetitions.
"""
import argparse
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


ACCESSION = "GSE36382"
EXPRESSION_SCALE = "quantile_normalized_log2"
PREPROCESSING = "center_only"
DATA_DIR = Path(__file__).resolve().parent / ACCESSION
SOURCE = DATA_DIR / "GSE36382_series_matrix.txt.gz"
PANEL = DATA_DIR / "probes.tsv"
# The pool permutation is tied to this release's original sample order.
SERIES_SHA256 = "ec0f564b4dbc776b752ff37a9aca1bd1c38c6c979da069692471a35b774dd6a9"
PANEL_SHA256 = "3f18b587754b82c05eb4df725800f681e87edb287213cce692996b0e6f4c280c"
N_SERIES, N_TRAIN_POOL, POOL_SEED = 991, 400, 2025
N_TEST = N_SERIES - N_TRAIN_POOL
N_TRAIN, N_PROBES = 120, 1162
N_SPLITS, DEFAULT_SEED, DEVELOPMENT_SEED = 50, 2025, 2026
SPLIT_VERSION = "ship-1162-fixed-test-splits-v2"


def pool_indices(development=False):
    """Original GEO column positions, training pool first, fixed test set last."""
    order = np.random.default_rng(POOL_SEED).permutation(N_SERIES)
    return order[:N_TRAIN_POOL] if development else order


def split_indices(seed, *, development=False):
    """Row positions in pool order. Only the pilot uses the training complement."""
    order = np.random.default_rng(seed).permutation(N_TRAIN_POOL)
    test = order[N_TRAIN:] if development else np.arange(N_TRAIN_POOL, N_SERIES)
    return order[:N_TRAIN], test


def panel_ids():
    if sha256(PANEL.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != PANEL_SHA256:
        raise ValueError("Unexpected SHIP probe list or probe order")
    with PANEL.open(encoding="utf-8", newline="") as f:
        probes = [row["probe_id"] for row in csv.DictReader(f, delimiter="\t")]
    if len(probes) != N_PROBES or len(set(probes)) != N_PROBES or not all(probes):
        raise ValueError(f"Expected {N_PROBES} distinct probe IDs in {PANEL}")
    return np.asarray(probes)


def _read_geo(path, probes, indices):
    """Stream the original GEO series matrix with probes on rows."""
    columns = {pid: j for j, pid in enumerate(probes)}
    X = np.empty((len(indices), len(probes)), dtype=np.float64)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            if line.strip() == "!series_matrix_table_begin":
                break
        header = next(csv.reader(f, delimiter="\t"), [])
        if (len(header) != N_SERIES + 1 or header[0] != "ID_REF"
                or len(set(header[1:])) != N_SERIES or not all(header[1:])):
            raise ValueError("Expected the original GEO header with distinct sample IDs")
        for line in f:
            if line.strip() == "!series_matrix_table_end":
                break
            if line.split("\t", 1)[0].strip('"') not in columns:
                continue
            row = next(csv.reader([line], delimiter="\t"))
            j = columns[row[0]]
            if j is None or len(row) != N_SERIES + 1:
                raise ValueError(f"Duplicate or malformed probe {row[0]}")
            X[:, j] = [row[i + 1] for i in indices]
            columns[row[0]] = None
        else:
            raise ValueError("Incomplete GEO series matrix")
    missing = [pid for pid, j in columns.items() if j is not None]
    if missing:
        raise ValueError(f"Missing {len(missing)} panel probes, including {missing[0]}")
    return X, np.asarray(header[1:])[indices]


def _read_panel(path, probes, indices, development):
    """Read the original panel, or just the training pool for the internal pilot."""
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive.get("probe_ids"), probes):
            raise ValueError(f"Unexpected probe panel in {path}")
        if not development and "X_test" not in archive:
            raise ValueError(f"Missing fixed test pool in {path}. Use --development for a pilot archive.")

        def read_pool(key, expected):
            if not np.array_equal(archive.get(key + "_indices"), expected):
                raise ValueError(f"Missing or unexpected {key} pool in {path}")
            X = np.asarray(archive.get("X_" + key), dtype=np.float64, order="C")
            samples = archive.get(key + "_sample_ids")
            if samples is None and development:
                # discovery400.npz retains positions but not GSM labels.
                samples = np.asarray([f"geo_column_{i}" for i in expected])
            if (X.shape != (len(expected), N_PROBES) or samples is None
                    or samples.shape != (len(expected),)):
                raise ValueError(f"Invalid {key} pool or sample IDs in {path}")
            return X, samples

        train, train_ids = read_pool("train", indices[:N_TRAIN_POOL])
        if development:
            return train, train_ids
        test, test_ids = read_pool("test", indices[N_TRAIN_POOL:])
        # Both arrays in SHIP-1162.npz have the original 400-person mean removed.
        offset = archive.get("train_mean")
        if offset is None or offset.shape != (N_PROBES,):
            raise ValueError("Missing or invalid SHIP-1162 training offset")
        X = np.concatenate((train, test))
        X += offset
        return X, np.concatenate((train_ids, test_ids))


def read_matrix(path, *, development=False):
    """Return the ordered series (pilot: training pool only), sample IDs and probes."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing SHIP-TREND source {path}. See data/README.md.")
    probes = panel_ids()
    indices = pool_indices(development)
    if path.suffix == ".npz":
        X, samples = _read_panel(path, probes, indices, development)
    else:
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != SERIES_SHA256:
                raise ValueError("Unexpected GEO archive. Check the original sample order and release.")
        X, samples = _read_geo(path, probes, indices)
    if (X.shape != (len(indices), N_PROBES) or not np.isfinite(X).all()
            or samples is None or samples.shape != (len(indices),)
            or len(set(samples)) != len(indices) or not all(samples)):
        raise ValueError(f"Invalid SHIP-TREND matrix or sample IDs in {path}")
    return X, samples, probes


def preprocess(X, sample_ids, probe_ids, seed=DEFAULT_SEED, *, development=False):
    """Centre the fit on its own subset. The fixed test set is for covariance only."""
    n = N_TRAIN_POOL if development else N_SERIES
    if (np.shape(X) != (n, N_PROBES) or np.shape(sample_ids) != (n,)
            or not np.array_equal(probe_ids, panel_ids())):
        raise ValueError("Unexpected SHIP pool or probe panel")
    train_idx, test_idx = split_indices(seed, development=development)
    train = np.ascontiguousarray(X[train_idx], dtype=np.float64)
    test = np.ascontiguousarray(X[test_idx], dtype=np.float64)
    train_mean = train.mean(axis=0)
    # Preserve the original pilot archive. A shift has no effect on sample covariance.
    test_mean = train_mean if development else test.mean(axis=0)
    return dict(
        accession=ACCESSION, expression_scale=EXPRESSION_SCALE, preprocessing=PREPROCESSING,
        pool="development" if development else "fixed_test",
        X_train=train - train_mean, X_test=test - test_mean, train_mean=train_mean,
        train_sample_ids=sample_ids[train_idx], test_sample_ids=sample_ids[test_idx],
        probe_ids=probe_ids, train_indices=train_idx, test_indices=test_idx, seed=np.int64(seed),
    )


def array_hash(array):
    """Hash C-order bytes, using little-endian storage for cross-platform use."""
    a = np.asarray(array)
    return sha256(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))).hexdigest()


def source_hash(X, sample_ids, probe_ids):
    hashes = [array_hash(a) for a in (X, sample_ids, probe_ids)]
    return sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()


def _split_record(split, index):
    return dict(split=index, split_seed=int(split["seed"]),
                train_indices=split["train_indices"].tolist(),
                test_indices=split["test_indices"].tolist(),
                X_train_sha256=array_hash(split["X_train"]),
                X_test_sha256=array_hash(split["X_test"]))


def reconstruct_split(X, sample_ids, probe_ids, record):
    """Check the saved order and both matrix hashes against the recorded split seed."""
    split = preprocess(X, sample_ids, probe_ids, seed=record["split_seed"])
    if _split_record(split, record["split"]) != record:
        raise ValueError(f"Split {record['split']} differs from the split manifest")
    return split


def build_manifest(X, sample_ids, probe_ids, seed=DEFAULT_SEED):
    """All split indices are relative to sample_ids, not the original 991 columns."""
    splits = [_split_record(preprocess(X, sample_ids, probe_ids, seed + i), i + 1)
              for i in range(N_SPLITS)]
    return dict(version=SPLIT_VERSION, accession=ACCESSION, pool="fixed_test",
                expression_scale=EXPRESSION_SCALE, preprocessing=PREPROCESSING,
                input_sha256=source_hash(X, sample_ids, probe_ids),
                pool_seed=POOL_SEED, geo_indices=pool_indices().tolist(),
                sample_ids=sample_ids.tolist(), probe_ids=probe_ids.tolist(),
                n_samples=N_SERIES, n_train_pool=N_TRAIN_POOL, n_train=N_TRAIN,
                n_unused=N_TRAIN_POOL - N_TRAIN, n_test=N_TEST,
                p=N_PROBES, n_splits=N_SPLITS, splits=splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE,
                        help="GSE36382 series matrix (.txt.gz) or SHIP-1162.npz")
    parser.add_argument("--seed", type=int, help="First split seed (2025; development 2026)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="Write one centered .npz split")
    output.add_argument("--manifest", type=Path, help="Write 50 training subsets and the fixed test set to JSON")
    parser.add_argument("--development", action="store_true",
                        help="Use only the original 400 development rows for one 120/280 split")
    args = parser.parse_args()
    if args.development and args.manifest:
        parser.error("The repeated-split manifest requires the full training pool and fixed test set")
    seed = args.seed
    if seed is None:
        seed = DEVELOPMENT_SEED if args.development else DEFAULT_SEED
    if not 0 <= seed <= np.iinfo(np.int64).max - (N_SPLITS - 1 if args.manifest else 0):
        parser.error("Split seeds must be nonnegative signed 64-bit integers")
    filename = "development_centered.npz" if args.development else "processed_centered.npz"
    target = args.manifest or args.output or DATA_DIR / filename
    if target.suffix != (".json" if args.manifest else ".npz"):
        parser.error("Use .json for --manifest or .npz for --output")
    if target.resolve() == args.source.resolve():
        parser.error("Output must differ from the source")
    raw = read_matrix(args.source, development=args.development)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=target.parent, delete=False, suffix=".tmp")
    staged = Path(tmp.name)
    try:
        with tmp:
            if args.manifest:
                manifest = build_manifest(*raw, seed=seed)
                tmp.write((json.dumps(manifest, separators=(",", ":")) + "\n").encode())
            else:
                np.savez_compressed(tmp, **preprocess(*raw, seed=seed, development=args.development))
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
