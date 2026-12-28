"""Rebuild the 50 centre-only GSE3494 splits used in Section 6.2."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


SOURCE = Path(__file__).resolve().parent / "GSE3494" / "GSE3494-GPL96_series_matrix.txt.gz"
N_SPLITS = 50
_REFERENCE = SOURCE.with_name("splits.json")
# Canonical JSON of the shared identities from the SRSR and Vanilla records.
_REFERENCE_SHA256 = "a5b2eb1b3e408400fabd79f48b6d4c88fe24420b58ab8f4cca09e740b309fb9a"


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _array_hash(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def _read_expression(source):
    """Read the Series Matrix table once, retaining the original ID order for hashing."""
    if not Path(source).is_file():
        raise FileNotFoundError(
            f"Missing GPL96 matrix {source}. See data/README.md or pass --source PATH."
        )
    with gzip.open(source, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if ["!series_matrix_table_begin"] not in rows:
            raise ValueError("Missing GEO table in GPL96 input")
        header = next(rows, [])
        if len(header) != 252 or header[0] != "ID_REF":
            raise ValueError("Expected the GPL96 table with 251 sample IDs")
        probes = []
        values = np.empty((22_283, 251), dtype=np.float64)
        for i, row in enumerate(rows):
            if row == ["!series_matrix_table_end"]:
                break
            if i >= len(values) or len(row) != len(header):
                raise ValueError(f"Unexpected GPL96 probe row {i + 1}")
            probes.append(row[0])
            values[i] = row[1:]
        else:
            raise ValueError("Unterminated GPL96 table")
    if len(probes) != len(values) or not np.isfinite(values).all():
        raise ValueError("Expected 22,283 probes with finite measurements")
    return values.T, np.asarray(header[1:]), np.asarray(probes)


def _split(expression, seed, *, n_train=200, p=1000):
    """Rank eligible probes on training data. Preserve the log-expression scale."""
    order = np.random.default_rng(seed).permutation(len(expression))
    train = expression[order[:n_train]]
    variance = np.var(train, axis=0, ddof=1)
    columns = np.argsort(-variance, kind="stable")[:p]
    # Keep the reduction in row-major order for bitwise agreement with SRSR_GS.
    selected = train.take(columns, axis=1)
    offset = selected.mean(axis=0)
    heldout = expression[np.ix_(order[n_train:], columns)]
    return selected - offset, heldout - offset


def load_study(source=SOURCE):
    """Verify the source, all 50 split identities and both matrices before any fit."""
    reference = json.loads(_REFERENCE.read_text(encoding="utf-8"))
    if _digest(reference) != _REFERENCE_SHA256:
        raise ValueError(f"Unexpected SRSR_GS split reference in {_REFERENCE}")
    x, samples, probes = _read_expression(source)
    fingerprint = _digest([_array_hash(a) for a in (x, samples, probes)])
    if fingerprint != reference["input_sha256"]:
        raise ValueError(f"GPL96 input fingerprint differs from SRSR_GS: {source}")

    # Remove the 68 control probes once. Recompute the selection for each split.
    eligible = x[:, ~np.char.startswith(probes, "AFFX-")]
    splits = []
    for record in reference["splits"]:
        train, test = _split(eligible, record["split_seed"])
        for key, array in (("X_train", train), ("X_test", test)):
            if _array_hash(array) != record[key + "_sha256"]:
                raise ValueError(f"Split {record['split']} {key} differs from SRSR_GS")
        splits.append(dict(record, X_train=train, X_test=test))
    return fingerprint, splits
