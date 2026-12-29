"""Chain-boundary checkpoints and the two Section 6.2 tables."""

import hashlib
import json
import math
from zipfile import BadZipFile

import numpy as np

from simulation_studies._checkpoints import atomic_output, write_json
from simulation_studies.ESS import ESS_SUMMARY_KEYS


STARTS = {"ppca": "ppca", "standard_normal": "official"}


def digest(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def read_json(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def identity(config_id, split):
    fields = ("split", "split_seed", "seeds", "X_train_sha256", "X_test_sha256")
    return dict(config_id=config_id, sampler="cusp", preprocessing="center_only",
                **{field: split[field] for field in fields})


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_metrics(metrics, n_keep):
    """Check both newly computed and restored chain summaries."""
    if not isinstance(metrics, dict) or metrics.keys() != {
        "covariance_ess", "heldout_covariance_loss", "sampling_sec"
    }:
        raise ValueError("Expected nine chain statistics")
    ess = metrics["covariance_ess"]
    if (not isinstance(ess, dict) or ess.keys() != set(ESS_SUMMARY_KEYS)
            or not all(_number(x) for x in ess.values())
            or not 0 < ess["min"] <= ess["q25"] <= ess["median"] <= ess["q75"] <= ess["max"] <= n_keep
            or not 0 < ess["mean"] <= n_keep or ess["sd"] < 0
            or not _number(metrics["heldout_covariance_loss"])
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
    if (pair.keys() != {"identity", "chains", "covariance_discrepancy"}
            or pair.get("identity") != key or not isinstance(chains, dict)
            or chains.keys() != STARTS.keys() or not _number(dis) or dis < 0):
        raise ValueError(f"Invalid CUSP checkpoint {path}")
    for metrics in chains.values():
        validate_metrics(metrics, n_keep)


def load_pair(path, key, n_keep):
    pair = read_json(path)
    checksum = pair.pop("checksum", None)
    _validate_pair(pair, key, n_keep, path)
    if digest(pair) != checksum:
        raise ValueError(f"Invalid CUSP checkpoint {path}")
    return pair


def save_pair(path, key, ppca, normal, dis, n_keep):
    pair = dict(identity=key, chains=dict(ppca=ppca, standard_normal=normal),
                covariance_discrepancy=dis)
    _validate_pair(pair, key, n_keep, path)
    write_json(path, dict(pair, checksum=digest(pair)))
    return load_pair(path, key, n_keep)


def _cell(values):
    x = np.asarray(values, dtype=np.float64)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if x.size > 1 else None)


def summarize(pairs, config):
    """Match the SRSR_GS table schema. Each split has equal weight."""
    if set(pairs) != set(range(1, config["n_splits"] + 1)):
        raise ValueError("Missing or unexpected split in the summary")
    ordered = [pairs[i] for i in sorted(pairs)]
    rows, losses, times = [], {}, {}
    for start in STARTS:
        draws = [pair["chains"][start] for pair in ordered]
        stats = {k: _cell([row["covariance_ess"][k] for row in draws]) for k in ESS_SUMMARY_KEYS}
        rows.append(dict(init_key=start, sampler_key="cusp", **stats))
        losses[start] = _cell([row["heldout_covariance_loss"] for row in draws])
        times[start] = _cell([row["sampling_sec"] for row in draws])
    dis = _cell([pair["covariance_discrepancy"] for pair in ordered])
    table6 = dict(covariance_discrepancy={"cusp": dis}, heldout_covariance_loss={"cusp": losses},
                  runtime_sec={"cusp": times})
    return dict(config_id=digest(config), n_splits=len(ordered), smoke=config["smoke"],
                table5_covariance_ess=rows, table6_summary=table6)


def report(summary):
    """Round for display only, following Tables 5 and 6."""
    def fmt(cell, digits):
        s = f"{cell['mean']:.{digits}f}"
        if cell["sd"] is not None:
            s += f" ({cell['sd']:.{digits}f})"
        return s

    print("SMOKE CHECK (1 split)" if summary["smoke"] else f"CUSP ({summary['n_splits']} splits)")
    print("Table 5 | init | min | q25 | median | q75 | max | mean | SD")
    for row in summary["table5_covariance_ess"]:
        print(row["init_key"], *(fmt(row[k], 1) for k in ESS_SUMMARY_KEYS), sep=" | ")
    table = summary["table6_summary"]
    print("Table 6 | Dis |", fmt(table["covariance_discrepancy"]["cusp"], 4))
    for init in STARTS:
        print(init, "| loss", fmt(table["heldout_covariance_loss"]["cusp"][init], 4),
              "| sampling (s)", fmt(table["runtime_sec"]["cusp"][init], 2))
