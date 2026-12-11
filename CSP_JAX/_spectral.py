"""Spectral-varimax loading and noise seeds for the Gibbs sampler.

Adapted from LH_BFM's ``bfm._spectral.spectral_seeds`` at commit 57f74c3.
The input is already centered (when requested) and rounded to float32 by
the caller.  Host SVD and seed statistics use float64; the returned state
uses float32.  Only surplus loading columns consume random numbers.
"""

from numbers import Integral

import jax.numpy as jnp
import numpy as np

__all__ = ["spectral_seeds"]

_DTYPE = np.dtype(np.float32)
_NOISE_FLOOR_FRACTION = 0.05
_TAIL_ENERGY_FRACTION = 0.01


def _thin_svd_with_rank(X64):
    """Use the same float32 rank criterion for both data-driven starts."""
    _, singular_values, right_vectors = np.linalg.svd(X64, full_matrices=False)
    tolerance = max(X64.shape) * np.finfo(_DTYPE).eps * singular_values[0]
    rank = int(np.count_nonzero(singular_values > tolerance))
    return singular_values, right_vectors, rank, float(tolerance)


def _positive_floating(values, name):
    """Require finite, normal positive scales in inference precision."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=_DTYPE)
    if not np.isfinite(result).all() or np.any(result < np.finfo(_DTYPE).tiny):
        raise ValueError(
            f"spectral initialization requires {name} to be finite and "
            f"positive normal {_DTYPE.name} values; rescale the data"
        )
    return result


def spectral_seeds(X, H, *, seed=2026):
    """Build sorted spectral-varimax loadings and per-variable noise seeds.

    Parameters
    ----------
    X : array-like, shape (n, p)
        Prepared data.  This function never centers or standardizes it.
        Every variable must have nonzero sample variation after float32
        coercion.
    H : positive int
        Number of loading columns.  The retained spectral rank is
        ``min(H, numerical_rank(X))``.
    seed : nonnegative int, default 2026
        Local NumPy seed for columns beyond the numerical data rank.  It
        has no effect when all columns come from the SVD.

    Returns
    -------
    B0 : numpy.ndarray, shape (p, H), float32
        Rotated, completed and stably sorted initial loading matrix.
    sigma2_0 : numpy.ndarray, shape (p,), float32
        Residual second-moment seeds with a five-percent variance floor.
    info : dict
        Numerical-rank, tail, ordering and varimax diagnostics.
    """
    if isinstance(H, (bool, np.bool_)) or not isinstance(H, Integral) or H < 1:
        raise ValueError(f"H must be a positive integer, got {H!r}")
    if (isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, Integral) or seed < 0):
        raise ValueError(f"seed must be a nonnegative integer, got {seed!r}")
    H, seed = int(H), int(seed)
    try:
        X64 = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("X must be a finite two-dimensional numeric array") from exc
    if X64.ndim != 2 or X64.shape[0] < 2 or X64.shape[1] < 1:
        raise ValueError(
            "spectral initialization requires X with shape (n, p), "
            f"n >= 2 and p >= 1; got {X64.shape}"
        )
    if not np.isfinite(X64).all():
        raise ValueError("X must contain only finite values")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        X_prepared = X64.astype(_DTYPE)
    if not np.isfinite(X_prepared).all():
        raise ValueError(f"X overflows {_DTYPE.name}; rescale the data")
    # Match the precision used by inference before doing host float64 work.
    X64 = X_prepared.astype(np.float64)
    n, p = X64.shape
    constant_columns = np.flatnonzero(np.ptp(X64, axis=0) == 0.0)
    if constant_columns.size:
        preview = constant_columns[:10].tolist()
        suffix = " ..." if constant_columns.size > 10 else ""
        raise ValueError(
            "spectral initialization requires nonzero-variance variables; "
            f"constant column indices: {preview}{suffix}. Remove or handle "
            "these variables before fitting."
        )

    singular_values, right_vectors, numerical_rank, rank_tolerance = (
        _thin_svd_with_rank(X64)
    )
    r = min(H, numerical_rank)
    if r < 1:
        raise ValueError(
            f"X has no resolved nonzero singular direction in {_DTYPE.name}; "
            "rescale the data or reduce its dimensions"
        )
    B64 = np.zeros((p, H), dtype=np.float64)
    B64[:, :r] = right_vectors[:r].T * (singular_values[:r] / np.sqrt(n))

    # Fix the noise and sorting scales before rotation or tail perturbation.
    second_moment_x = np.einsum("ij,ij->j", X64, X64) / n
    explained = np.einsum("jk,jk->j", B64, B64)
    noise64 = np.maximum(
        second_moment_x - explained,
        _NOISE_FLOOR_FRACTION * second_moment_x,
    )
    noise_seed = _positive_floating(noise64, "noise seeds")
    variance_seed = _positive_floating(
        noise64 / n, "loading covariance diagonals",
    )

    varimax_n_iter = 0
    if r > 1:
        from ._rsp.kernels.varimax import varimax_batch

        spectral_loadings = jnp.asarray(B64[:, :r], dtype=_DTYPE)
        rotated, _, iterations = varimax_batch(
            spectral_loadings[None, :, :], polar="svd", return_n_iter=True,
        )
        B64[:, :r] = np.asarray(rotated[0])
        varimax_n_iter = int(iterations[0])

    tail_columns = H - r
    if tail_columns:
        rng = np.random.default_rng(seed)
        tail_scale = np.sqrt(
            noise64 * min(1.0 / n, _TAIL_ENERGY_FRACTION / tail_columns)
        )
        B64[:, r:] = tail_scale[:, None] * rng.standard_normal((p, tail_columns))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        B0 = B64.astype(_DTYPE)
    if not np.isfinite(B0).all():
        raise ValueError(
            f"spectral loading means overflow {_DTYPE.name}; rescale the data"
        )
    if np.any(np.all(B0 == 0.0, axis=0)):
        raise ValueError(
            "a spectral initial loading column underflowed to zero in "
            f"{_DTYPE.name}; rescale the data"
        )

    # Sort using the actual stored means and rounded covariance diagonals.
    second_moment_B = (
        B0.astype(np.float64) ** 2
        + variance_seed.astype(np.float64)[:, None]
    )
    column_sums = np.sqrt(np.sqrt(second_moment_B)).sum(axis=0)
    permutation = np.argsort(-column_sums, kind="stable")
    info = {
        "method": "spectral_varimax",
        "precision": _DTYPE.name,
        "seed": seed,
        "numerical_rank": numerical_rank,
        "initial_rank": r,
        "tail_columns": tail_columns,
        "rank_tolerance": float(rank_tolerance),
        "rank_precision": _DTYPE.name,
        "svd_precision": "float64",
        "noise_floor_fraction": _NOISE_FLOOR_FRACTION,
        "tail_energy_fraction": _TAIL_ENERGY_FRACTION,
        "covariance_scale": "noise_seed / n",
        "noise_seed_min": float(noise_seed.min()),
        "noise_seed_max": float(noise_seed.max()),
        "column_permutation": permutation.tolist(),
        "varimax_n_iter": varimax_n_iter,
    }
    return B0[:, permutation], noise_seed, info
