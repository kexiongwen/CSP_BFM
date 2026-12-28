"""GSE3494 splits shared with the centre-only SRSR_GS run."""

from hashlib import sha256
import json

import numpy as np
import pytest

from data import preprocess as prep


def test_selection_uses_training_only_and_centres_without_scaling():
    # Probes 0 and 2 tie for second. Probe 3 varies only in held-out rows.
    seed = 18
    x = np.empty((5, 4))
    x[np.random.default_rng(seed).permutation(5)] = [
        [3, 10, 9,  0],
        [5, 16, 7,  0],
        [7, 22, 5,  0],
        [9, 12, 8,  1e6],
        [8, 25, 8, -1e6],
    ]
    train, test = prep._split(x, seed, n_train=3, p=2)
    np.testing.assert_array_equal(train, [[-6, -2], [0, 0], [6, 2]])
    np.testing.assert_array_equal(test, [[-4, 4], [9, 3]])


def test_reference_seeds_and_order():
    ref = json.loads(prep._REFERENCE.read_text())
    assert ref["preprocessing"] == "center_only"
    assert len(ref["splits"]) == prep.N_SPLITS == 50
    for i, rec in enumerate(ref["splits"], start=1):
        assert rec["split"] == i and rec["split_seed"] == 2024 + i
        assert rec["seeds"] == {
            key: int(np.random.SeedSequence([2026, i, j]).generate_state(1)[0])
            for j, key in enumerate(("ppca", "standard_normal", "init_seed"))
        }


def test_reject_modified_seeds_and_source(tmp_path, monkeypatch):
    ref = json.loads(prep._REFERENCE.read_text())
    ref["splits"][-1]["seeds"]["ppca"] += 1
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(ref))
    with monkeypatch.context() as m:
        m.setattr(prep, "_REFERENCE", path)
        with pytest.raises(ValueError, match="split reference"):
            prep.load_study()

    monkeypatch.setattr(prep, "_read_expression", lambda path: (np.zeros((2, 1)), [], []))
    with pytest.raises(ValueError, match="input fingerprint"):
        prep.load_study()


@pytest.mark.skipif(not prep.SOURCE.exists(), reason="GSE3494 raw matrix not installed")
def test_all_srsr_training_and_test_fingerprints():
    fingerprint, splits = prep.load_study()
    assert fingerprint == "179c35df814c396b9845bb29547ea0ebcc83f359a5355842964df02f4860a9a4"
    assert len(splits) == 50
    for split in splits:
        for key, n in (("X_train", 200), ("X_test", 51)):
            x = split[key]
            assert x.shape == (n, 1000) and x.dtype == np.float64
            assert sha256(x.tobytes()).hexdigest() == split[key + "_sha256"]
        np.testing.assert_allclose(split["X_train"].mean(axis=0), 0, atol=1e-12)
        assert not np.allclose(split["X_train"].std(axis=0, ddof=1), 1.)
