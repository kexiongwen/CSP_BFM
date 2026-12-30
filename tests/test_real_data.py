"""SHIP input failures and reproducibility checks using synthetic GEO rows only."""

import gzip
from hashlib import sha256

import numpy as np
import pytest

from data import preprocess as prep, real_experiment as study
from data.test_ship import tiny


def test_reject_changed_archive_before_parsing(tiny, monkeypatch):
    monkeypatch.setattr(prep, "SERIES_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="Unexpected GEO archive"):
        prep.read_matrix(tiny[0])


@pytest.mark.parametrize("defect, message", [
    ("duplicate_id", "distinct sample IDs"),
    ("missing_probe", "Missing 1 panel"),
    ("duplicate_probe", "Duplicate or malformed"),
    ("short_row", "Duplicate or malformed"),
    ("nonfinite", "Invalid SHIP-TREND matrix"),
    ("incomplete", "Incomplete GEO"),
])
def test_bad_geo_records(tiny, monkeypatch, defect, message):
    path, _ = tiny
    with gzip.open(path, "rt") as f:
        lines = f.readlines()
    if defect == "duplicate_id":
        lines[1] = lines[1].replace('"GSM1"', '"GSM0"')
    elif defect == "missing_probe":
        del lines[2]
    elif defect == "duplicate_probe":
        lines.insert(2, lines[2])
    elif defect == "short_row":
        lines[2] = lines[2].rsplit("\t", 1)[0] + "\n"
    elif defect == "nonfinite":
        lines[2] = lines[2].rsplit("\t", 1)[0] + "\tnan\n"
    else:
        lines.pop()
    with gzip.open(path, "wt") as f:
        f.writelines(lines)
    monkeypatch.setattr(prep, "SERIES_SHA256", sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match=message):
        prep.read_matrix(path)


def test_custom_subset_seed_and_reconstruction(tiny):
    raw = prep.read_matrix(tiny[0])
    manifest = prep.build_manifest(*raw, seed=481)
    assert manifest["input_sha256"] == prep.source_hash(*raw)
    assert manifest["geo_indices"] == prep.pool_indices().tolist()
    for i, record in enumerate(manifest["splits"], start=1):
        assert (record["split"], record["split_seed"]) == (i, 480 + i)
        data = prep.reconstruct_split(*raw, record)
        for key in ("X_train", "X_test"):
            a = data[key]
            assert a.dtype == np.float64 and a.flags.c_contiguous
            assert record[key + "_sha256"] == sha256(a.astype("<f8").tobytes()).hexdigest()
            with pytest.raises(ValueError, match="split manifest"):
                prep.reconstruct_split(*raw, dict(record, **{key + "_sha256": "bad"}))


def test_prepared_single_split_rejects_corrupt_arrays(tiny, tmp_path):
    d = prep.preprocess(*prep.read_matrix(tiny[0]))
    path = tmp_path / "one.npz"
    overlap = d["test_sample_ids"].copy()
    overlap[0] = d["train_sample_ids"][0]
    for field, value, msg in [
        ("X_train", d["X_train"].astype(np.float32), "precision"),
        ("X_test", d["X_test"] + 1., "centred"),
        ("X_train", np.full_like(d["X_train"], np.inf), "entries"),
        ("test_sample_ids", overlap, "disjoint"),
        ("accession", "wrong-series", "accession"),
    ]:
        np.savez(path, **dict(d, **{field: value}))
        with pytest.raises(ValueError, match=msg):
            study.load_ship_data(path)
    with pytest.raises(ValueError, match="single split"):
        study.run(data_path=path, split_seed=1, check_only=True)
