"""Chain-boundary checkpoints and the two Section 6.2 tables."""

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from ._sampler import NAME, STARTS
from .metrics import ESS_SUMMARY_KEYS
from . import preprocess


@contextmanager
def atomic_output(path: Path):
    """Only a closed, successfully written file can become a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            yield tmp
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    with atomic_output(path) as tmp:
        tmp.write(json.dumps(payload, indent=2, allow_nan=False).encode("utf-8"))


def digest(payload):
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def identity(config_id, split):
    fields = ("split", "split_seed", "seeds", "X_train_sha256", "X_test_sha256")
    return dict(config_id=config_id, sampler=NAME, preprocessing=preprocess.PREPROCESSING,
                **{field: split[field] for field in fields})


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_metrics(metrics, n_keep):
    """Check both newly computed and restored chain summaries."""
    if not isinstance(metrics, dict) or metrics.keys() != {
        "covariance_ess", "heldout_covariance_loss", "sampling_sec", "constant_covariance_traces"
    }:
        raise ValueError("Missing or unexpected chain statistics")
    ess = metrics["covariance_ess"]
    constants = metrics["constant_covariance_traces"]
    p = preprocess.N_PROBES
    if (type(constants) is not int or not 0 <= constants < p * (p + 1) // 2
            or not isinstance(ess, dict) or ess.keys() != set(ESS_SUMMARY_KEYS)
            or not all(_number(x) for x in ess.values())
            or not 0 < ess["min"] <= ess["q25"] <= ess["median"] <= ess["q75"] <= ess["max"] <= n_keep
            or not 0 < ess["mean"] <= n_keep or ess["sd"] < 0
            or not _number(metrics["heldout_covariance_loss"]) or metrics["heldout_covariance_loss"] < 0
            or not _number(metrics["sampling_sec"]) or metrics["sampling_sec"] < 0):
        raise ValueError("Invalid covariance ESS, loss or sampling time")


def save_ppca(path, key, metrics, sigma):
    """Keep just enough of the PPCA fit to compute Dis after an interruption."""
    upper = sigma[np.triu_indices(len(sigma))]
    meta = dict(identity=key, ppca=metrics, sha256=hashlib.sha256(upper).hexdigest())
    with atomic_output(path) as f:
        np.savez(f, metadata=json.dumps(meta, allow_nan=False), checksum=digest(meta),
                 sigma_upper=upper)


def load_ppca(path, key, p, n_keep):
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            upper = data["sigma_upper"]
            if (data["checksum"].item() != digest(meta) or meta["identity"] != key
                    or upper.shape != (p * (p + 1) // 2,) or upper.dtype != np.float64
                    or not np.isfinite(upper).all()
                    or hashlib.sha256(upper).hexdigest() != meta["sha256"]):
                raise ValueError("PPCA checkpoint mismatch")
            validate_metrics(meta["ppca"], n_keep)
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid PPCA checkpoint {path}") from exc
    i, j = np.triu_indices(p)
    sigma = np.empty((p, p), dtype=np.float64)
    sigma[i, j] = sigma[j, i] = upper
    return meta["ppca"], sigma


def _validate_pair(pair, key, n_keep, path):
    """Check both chain summaries and the unbounded, nonnegative Dis."""
    chains = pair.get("chains")
    dis = pair.get("covariance_discrepancy")
    if (pair.keys() != {"identity", "chains", "covariance_discrepancy", "sample_covariance_loss"}
            or not _number(pair.get("sample_covariance_loss")) or pair["sample_covariance_loss"] < 0
            or pair.get("identity") != key or not isinstance(chains, dict)
            or chains.keys() != STARTS.keys() or not _number(dis) or dis < 0):
        raise ValueError(f"Invalid {NAME} checkpoint {path}")
    for metrics in chains.values():
        validate_metrics(metrics, n_keep)


def load_pair(path, key, n_keep):
    pair = read_json(path)
    checksum = pair.pop("checksum", None)
    _validate_pair(pair, key, n_keep, path)
    if digest(pair) != checksum:
        raise ValueError(f"Invalid {NAME} checkpoint {path}")
    return pair


def save_pair(path, key, ppca, normal, dis, baseline, n_keep):
    pair = dict(identity=key, chains=dict(ppca=ppca, standard_normal=normal),
                covariance_discrepancy=dis, sample_covariance_loss=baseline)
    _validate_pair(pair, key, n_keep, path)
    write_json(path, dict(pair, checksum=digest(pair)))
    return load_pair(path, key, n_keep)


def _cell(values):
    x = np.asarray(values, dtype=np.float64)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if x.size > 1 else None)


def summarize(pairs, config):
    """Use the SRSR_GS table schema. Compute paired differences before averaging."""
    if set(pairs) != set(range(1, config["n_splits"] + 1)):
        raise ValueError("Missing or unexpected split in the summary")
    ordered = [pairs[i] for i in sorted(pairs)]
    baseline = [pair["sample_covariance_loss"] for pair in ordered]
    total = config["p"] * (config["p"] + 1) // 2
    rows, losses, times, deltas = [], {}, {}, {}
    for start in STARTS:
        draws = [pair["chains"][start] for pair in ordered]
        stats = {k: _cell([row["covariance_ess"][k] for row in draws]) for k in ESS_SUMMARY_KEYS}
        constants = [row["constant_covariance_traces"] for row in draws]
        rows.append(dict(init_key=start, sampler_key=NAME, constant_count=_cell(constants),
                         constant_fraction=_cell(np.asarray(constants) / total), **stats))
        values = [row["heldout_covariance_loss"] for row in draws]
        losses[start] = _cell(values)
        deltas[start] = _cell([x - b for x, b in zip(values, baseline, strict=True)])
        times[start] = _cell([row["sampling_sec"] for row in draws])
    dis = _cell([pair["covariance_discrepancy"] for pair in ordered])
    table6 = dict(covariance_discrepancy={NAME: dis}, heldout_covariance_loss={NAME: losses},
                  sample_covariance_loss=_cell(baseline), loss_minus_sample_covariance={NAME: deltas},
                  runtime_sec={NAME: times})
    return dict(config_id=digest(config), n_splits=len(ordered), smoke=config["smoke"],
                pool=config["pool"], table5_covariance_ess=rows, table6_summary=table6)


def report(summary):
    """Round for display only, following Tables 5 and 6."""
    def fmt(cell, digits):
        s = f"{cell['mean']:.{digits}f}"
        if cell["sd"] is not None:
            s += f" ({cell['sd']:.{digits}f})"
        return s

    print("SMOKE CHECK (1 split)" if summary["smoke"] else f"{NAME.upper()} ({summary['n_splits']} splits)")
    print("Table 5 | init | min | q25 | median | q75 | max | mean | SD")
    for row in summary["table5_covariance_ess"]:
        print(row["init_key"], *(fmt(row[k], 1) for k in ESS_SUMMARY_KEYS), sep=" | ")
    table = summary["table6_summary"]
    print("Table 6 | Dis |", fmt(table["covariance_discrepancy"][NAME], 4))
    print("Training sample covariance loss |", fmt(table["sample_covariance_loss"], 7))
    for init in STARTS:
        print(init, "| loss", fmt(table["heldout_covariance_loss"][NAME][init], 7),
              "| paired difference", fmt(table["loss_minus_sample_covariance"][NAME][init], 7),
              "| sampling (s)", fmt(table["runtime_sec"][NAME][init], 2))
