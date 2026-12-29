"""Validate the 50 TCGA-PANCAN splits shared with SRSR_GS (Section 6.2).

The archive reader and byte layout follow SRSR_GS/data/preprocess.py
at cd37d63. Only the raw matrix and ordered split records persist between fits.
"""

import csv
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np


ACCESSION = "TCGA-PANCAN"
EXPRESSION_SCALE = "as_published"
PREPROCESSING = "center_only"
DATA_DIR = Path(__file__).resolve().parent / ACCESSION
SOURCE = DATA_DIR / "TCGA-PANCAN-HiSeq-801x20531.tar.gz"
N_SAMPLES, N_GENES = 801, 20_531
N_TRAIN, N_SELECTED = 400, 2_000
N_SPLITS, DEFAULT_SEED = 50, 2025
_REFERENCE = DATA_DIR / "splits.json"
SPLITS_SHA256 = "ad84a77db6cbde0166d50c7634bc53addd4e9c011361187019efe165fb95ae4b"


def _read_expression(rows):
    genes = [f"gene_{i}" for i in range(N_GENES)]
    if next(rows, None) != ["", *genes]:
        raise ValueError("Expected the original TCGA-PANCAN gene IDs in order")
    values = np.empty((N_SAMPLES, N_GENES), dtype=np.float64)
    samples = []
    for i, row in enumerate(rows):
        if i >= N_SAMPLES or len(row) != N_GENES + 1 or row[0] != f"sample_{i}":
            raise ValueError(f"Invalid sample ID or gene count in data.csv row {i + 2}")
        samples.append(row[0])
        values[i] = row[1:]
    if len(samples) != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} samples in data.csv")
    if not np.isfinite(values).all():
        raise ValueError("TCGA-PANCAN contains non-finite expression values")
    return values, np.asarray(samples), np.asarray(genes)


def _read_labels(rows):
    if next(rows, None) != ["", "Class"]:
        raise ValueError("Invalid header in labels.csv")
    samples = []
    for row in rows:
        if len(row) != 2 or row[1] not in {"BRCA", "KIRC", "COAD", "LUAD", "PRAD"}:
            raise ValueError("Invalid cancer type in labels.csv")
        samples.append(row[0])
    return samples


def read_matrix(path):
    """Read the two CSV members without extracting files or transforming expression."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing TCGA-PANCAN archive {path}. See data/README.md.")
    readers = {"data.csv": _read_expression, "labels.csv": _read_labels}
    parsed = {}
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if name not in readers:
                continue
            if name in parsed or not member.isfile():
                raise ValueError(f"Expected one regular file named {name}")
            with archive.extractfile(member) as stream:
                rows = csv.reader(line.decode("utf-8") for line in stream)
                parsed[name] = readers[name](rows)
    if parsed.keys() != readers.keys():
        raise ValueError("Expected both data.csv and labels.csv in the TCGA-PANCAN archive")
    if not np.array_equal(parsed["data.csv"][1], parsed["labels.csv"]):
        raise ValueError("Sample IDs in labels.csv must match data.csv in order")
    return parsed["data.csv"]


def array_hash(array):
    """Hash C-order bytes, using little-endian storage for cross-platform use."""
    a = np.asarray(array)
    return sha256(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))).hexdigest()


def source_hash(X, sample_ids, gene_ids):
    hashes = [array_hash(a) for a in (X, sample_ids, gene_ids)]
    return sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()


def _split_indices(X, seed, *, n_train=N_TRAIN, p=N_SELECTED):
    """Pool all samples and break training-variance ties in original gene order."""
    order = np.random.default_rng(seed).permutation(len(X))
    train, test = order[:n_train], order[n_train:]
    variances = X[train].var(axis=0, ddof=1)
    genes = np.argsort(-variances, kind="stable")[:p]
    if genes.size != p or np.any(variances[genes] == 0):
        raise ValueError("Too few genes with positive training variance")
    return train, test, genes


def reconstruct_split(X, record):
    """Materialize one verified pair for both starts, using the training mean only."""
    genes = record["gene_indices"]
    # The row-major gather fixes the reduction order used for the reference hashes.
    train = X[np.ix_(record["train_indices"], genes)]
    test = X[np.ix_(record["test_indices"], genes)]
    mean = train.mean(axis=0)
    train -= mean
    test -= mean
    for key, array in (("X_train", train), ("X_test", test)):
        if array_hash(array) != record[key + "_sha256"]:
            raise ValueError(f"Split {record['split']} {key} differs from SRSR_GS")
    return dict(record, X_train=train, X_test=test)


def load_study(source=SOURCE):
    """Recompute every split and both hashes before fitting even a single chain."""
    raw = _REFERENCE.read_bytes()
    if sha256(raw).hexdigest() != SPLITS_SHA256:
        raise ValueError(f"Unexpected SRSR_GS split reference in {_REFERENCE}")
    reference = json.loads(raw)
    X, samples, genes = read_matrix(source)
    fingerprint = source_hash(X, samples, genes)
    if fingerprint != reference["input_sha256"]:
        raise ValueError(f"TCGA-PANCAN input fingerprint differs from SRSR_GS: {source}")

    records = reference["splits"]
    if len(records) != N_SPLITS:
        raise ValueError(f"Expected {N_SPLITS} TCGA-PANCAN splits")
    for i, record in enumerate(records, start=1):
        seed = DEFAULT_SEED + i - 1
        train, test, selected = _split_indices(X, seed)
        if (record["split"] != i or record["split_seed"] != seed
                or record["train_indices"] != train.tolist()
                or record["test_indices"] != test.tolist()
                or record["gene_indices"] != selected.tolist()):
            raise ValueError(f"Split {i} indices or seed differ from SRSR_GS")
        reconstruct_split(X, record)
    return fingerprint, records, X
