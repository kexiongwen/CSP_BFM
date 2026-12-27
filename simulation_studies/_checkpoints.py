"""Atomic, replication-level restart for the four Section 6.1 runs."""

import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .ESS import ESS_SUMMARY_KEYS


@contextmanager
def atomic_output(path: Path):
    """Publish a JSON checkpoint or a pending covariance only after a full write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, payload: dict):
    """Never replace a valid checkpoint with partial or non-standard JSON."""
    contents = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with atomic_output(path) as stream:
        stream.write(contents.encode("utf-8"))


def _valid_record(record, index, seed, init_seed, config):
    if not isinstance(record, dict):
        return False
    if (record.get("rep_index"), record.get("seed"), record.get("init_seed")) != (
        index, seed, init_seed
    ):
        return False
    info = record.get("initialization_info")
    if (not isinstance(info, dict) or info.get("method") != config["init_method"]
            or info.get("seed") != init_seed):
        return False
    if config["init_method"] == "ppca" and not info.get("ppca_q"):
        return False
    values = [record.get("sampling_sec"), record.get("relative_covariance_error")]
    for group in ("ess_nonzero", "ess_zero"):
        stats = record.get(group)
        if not isinstance(stats, dict) or set(stats) != set(ESS_SUMMARY_KEYS):
            return False
        values.extend(stats.values())
    return all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in values)


def resume(directory: Path, config: dict, seeds, init_seeds):
    """Check the entire saved prefix, even for a smaller --max-reps request."""
    records = {}
    for name in ("checkpoint.json", "summary.json"):
        path = directory / name
        if not path.exists():
            continue
        message = f"Incompatible or incomplete {path}. Check the run or use another --results-dir."
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(message) from exc
        if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in config.items()):
            raise ValueError(message)
        if name == "summary.json":
            # A checkpoint may be newer than the summary after an interruption.
            n = saved.get("n_replications")
            if type(n) is not int or not 0 < n <= len(records):
                raise ValueError(message)
            continue
        records = saved.get("replications")
        if not isinstance(records, dict) or len(records) > len(seeds):
            raise ValueError(message)
        for i in range(len(records)):
            if not _valid_record(records.get(str(i)), i, seeds[i], init_seeds[i], config):
                raise ValueError(f"{message} Invalid replication {i + 1}.")
    return records
