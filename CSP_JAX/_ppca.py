"""Closed-form probabilistic PCA seeds for the fixed-H Gibbs sampler."""

from numbers import Integral

import numpy as np

from ._spectral import _thin_svd_with_rank


def ppca_seeds(X, H, *, ppca_q=None):
    """Return float32 (p, H) principal loadings, (p,) noise and diagnostics.

    Use the sampler's prepared data without further centering. The PPCA
    maximum-likelihood solution uses R = I (Tipping & Bishop, 1999, eqs.
    7–8). Zero padding preserves its fitted covariance at truncation H.
    """
    if isinstance(H, (bool, np.bool_)) or not isinstance(H, Integral) or H < 2:
        raise ValueError(f"H must be an integer >= 2, got {H!r}")
    H = int(H)
    if ppca_q is not None and (
        isinstance(ppca_q, (bool, np.bool_)) or not isinstance(ppca_q, Integral)
    ):
        raise ValueError(f"ppca_q must be an integer or None, got {ppca_q!r}")

    with np.errstate(over="ignore", invalid="ignore"):
        X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError("PPCA requires finite float32 data with n >= 2 and p >= 1")
    n, p = X.shape
    d, vt, rank, tol = _thin_svd_with_rank(X.astype(np.float64))
    if rank < 2:
        raise ValueError(f"PPCA requires numerical rank >= 2, got {rank}")
    q_max = min(H - 1, rank - 1)
    q = q_max if ppca_q is None else int(ppca_q)
    if not 1 <= q <= q_max:
        raise ValueError(
            f"ppca_q must be in [1, {q_max}] for H={H} and numerical rank "
            f"{rank}, got {q}"
        )

    # Include every discarded direction, even below the rank tolerance.
    # For p > n the thin SVD omits p-n zeros, which still count in p-q.
    eigenvalues = d**2 / n
    noise = eigenvalues[q:].sum() / (p - q)
    # Both Gaussian solvers floor variances at sqrt(tiny). Reject a start
    # that would silently change the PPCA model in the first conditional.
    f32 = np.finfo(np.float32)
    if not np.sqrt(f32.tiny) <= noise <= f32.max:
        raise ValueError(
            f"PPCA noise variance {noise} is outside the float32 solver range; "
            "rescale the data or reduce ppca_q for a small residual variance"
        )
    sigma2 = np.full(p, noise, dtype=np.float32)
    B = np.zeros((p, H), dtype=np.float32)
    # The difference is nonnegative analytically. Ties can give an exact
    # zero, or a small negative value from rounding the tail average.
    scales = np.sqrt(np.maximum(eigenvalues[:q] - noise, 0.0))
    with np.errstate(over="ignore", invalid="ignore"):
        B[:, :q] = vt[:q].T * scales
    if not np.isfinite(B).all():
        raise ValueError("PPCA loadings overflow float32; rescale the data")

    info = {
        "method": "ppca",
        "ppca_q": q,
        "ppca_q_auto": ppca_q is None,
        "numerical_rank": rank,
        "rank_tolerance": tol,
        "tail_columns": H - q,
        "noise_variance": float(sigma2[0]),
        "precision": "float32",
        "svd_precision": "float64",
    }
    return B, sigma2, info
