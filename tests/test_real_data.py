"""TCGA-PANCAN input validation and matching with the shared SRSR_GS splits."""

from hashlib import sha256
from io import BytesIO
import json
import tarfile

import numpy as np
import pytest

from data import preprocess as prep


def test_selection_uses_training_only_and_centres_without_scaling():
    # Genes 0 and 2 tie for second. Gene 3 varies only in held-out rows.
    seed = 18
    order = np.random.default_rng(seed).permutation(5)
    x = np.empty((5, 4))
    x[order] = [
        [3, 10, 9,  0],
        [5, 16, 7,  0],
        [7, 22, 5,  0],
        [9, 12, 8,  1e6],
        [8, 25, 8, -1e6],
    ]
    original = x.copy()
    train, test, genes = prep._split_indices(x, seed, n_train=3, p=2)
    np.testing.assert_array_equal(train, order[:3])
    np.testing.assert_array_equal(test, order[3:])
    np.testing.assert_array_equal(genes, [1, 0])
    a = np.array([[-6, -2], [0, 0], [6, 2]], dtype="<f8")
    b = np.array([[-4, 4], [9, 3]], dtype="<f8")
    record = dict(split=1, train_indices=train, test_indices=test, gene_indices=genes,
                  X_train_sha256=sha256(a).hexdigest(), X_test_sha256=sha256(b).hexdigest())
    split = prep.reconstruct_split(x, record)
    np.testing.assert_array_equal(split["X_train"], a)
    np.testing.assert_array_equal(split["X_test"], b)
    np.testing.assert_array_equal(x, original)
    with pytest.raises(ValueError, match="X_test"):
        prep.reconstruct_split(x, dict(record, test_indices=test[::-1]))


def test_archive_members_and_sample_order(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "N_GENES", 2)
    monkeypatch.setattr(prep, "N_SAMPLES", 2)
    path = tmp_path / "tiny.tar.gz"
    data = b",gene_0,gene_1\nsample_0,1.25,4\nsample_1,3,2\n"
    labels = b",Class\nsample_0,BRCA\nsample_1,KIRC\n"

    def write(*members):
        with tarfile.open(path, "w:gz") as tar:
            for name, contents in members:
                member = tarfile.TarInfo("source/" + name)
                member.size = len(contents)
                tar.addfile(member, BytesIO(contents))

    write(("labels.csv", labels), ("data.csv", data))
    x, samples, genes = prep.read_matrix(path)
    np.testing.assert_array_equal(x, [[1.25, 4], [3, 2]])
    assert x.dtype == np.float64
    assert samples.tolist() == ["sample_0", "sample_1"]
    assert genes.tolist() == ["gene_0", "gene_1"]
    write(("data.csv", data), ("labels.csv", b",Class\nsample_1,KIRC\nsample_0,BRCA\n"))
    with pytest.raises(ValueError, match="Sample IDs"):
        prep.read_matrix(path)
    write(("data.csv", data), ("data.csv", data), ("labels.csv", labels))
    with pytest.raises(ValueError, match="one regular file"):
        prep.read_matrix(path)
    write(("data.csv", data))
    with pytest.raises(ValueError, match="both"):
        prep.read_matrix(path)


def test_reference_seeds_and_order():
    raw = prep._REFERENCE.read_bytes()
    assert sha256(raw).hexdigest() == prep.SPLITS_SHA256
    ref = json.loads(raw)
    assert ref["version"] == "tcga-pancan-splits-v1"
    assert ref["preprocessing"] == "center_only" and ref["expression_scale"] == "as_published"
    assert len(ref["splits"]) == prep.N_SPLITS == 50
    for i, rec in enumerate(ref["splits"], start=1):
        assert rec["split"] == i and rec["split_seed"] == 2024 + i
        order = np.random.default_rng(2024 + i).permutation(801)
        np.testing.assert_array_equal(rec["train_indices"], order[:400])
        np.testing.assert_array_equal(rec["test_indices"], order[400:])
        assert len(set(rec["gene_indices"])) == len(rec["gene_indices"]) == 2000
        assert all(0 <= j < 20531 for j in rec["gene_indices"])


def test_reject_modified_reference_and_source(tmp_path, monkeypatch):
    ref = json.loads(prep._REFERENCE.read_text())
    ref["splits"][-1]["gene_indices"].reverse()
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(ref))
    with monkeypatch.context() as m:
        m.setattr(prep, "_REFERENCE", path)
        with pytest.raises(ValueError, match="split reference"):
            prep.load_study()
    monkeypatch.setattr(prep, "read_matrix", lambda path: (np.zeros((2, 1)), [], []))
    with pytest.raises(ValueError, match="input fingerprint"):
        prep.load_study()


@pytest.mark.skipif(not prep.SOURCE.exists(), reason="TCGA-PANCAN archive not installed")
def test_all_srsr_training_and_test_fingerprints():
    fingerprint, records, x = prep.load_study()
    assert fingerprint == "f9c619bbc83b9ebbe3f35306f3405728d9be2ea9714d65e1540e75c439b18e94"
    assert x.shape == (801, 20531) and x.dtype == np.float64
    assert len(records) == 50
    for record in records:
        assert "X_train" not in record and "X_test" not in record
        split = prep.reconstruct_split(x, record)
        for key, n in (("X_train", 400), ("X_test", 401)):
            matrix = split[key]
            assert matrix.shape == (n, 2000) and matrix.dtype == np.float64
            assert sha256(matrix.astype("<f8", copy=False).tobytes()).hexdigest() == record[key + "_sha256"]
        np.testing.assert_allclose(split["X_train"].mean(axis=0), 0, atol=1e-12)
        assert not np.allclose(split["X_train"].std(axis=0, ddof=1), 1.)
