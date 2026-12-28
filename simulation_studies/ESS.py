"""Sections 6.1 and 6.2 covariance diagnostics for a single, ordered chain.

Match the Geyer initial monotone sequence convention of SRSR_GS. All
products, autocovariances and reductions here use float64. The sampler
keeps its own float32 precision. Only one tile of covariance trajectories
is materialized at a time, even when the full chain is on the GPU.
"""

from math import isqrt

import jax
import jax.numpy as jnp
import numpy as np


ESS_SUMMARY_KEYS = ("min", "q25", "median", "q75", "max", "mean", "sd")


def _fft_length(n):
    # Pad to at least 2n-1 for linear (not circular) autocovariances.
    return 1 << (2 * n - 2).bit_length()


@jax.jit
def _moments(x):
    """Mean and ESS along the last axis, retaining only complete lag pairs."""
    n = x.shape[-1]
    mean = x.mean(axis=-1)
    if n < 4:
        return mean, jnp.full_like(mean, jnp.nan)

    size = _fft_length(n)
    transform = jnp.fft.rfft(x - mean[..., None], n=size)
    ac = jnp.fft.irfft((transform * transform.conj()).real, n=size)
    # The denominator for every lag is the same, so it cancels in the ratio.
    paired = ac[..., :2 * (n // 2)].reshape(*x.shape[:-1], n // 2, 2).sum(-1)
    monotone = jax.lax.cummin(paired, axis=paired.ndim - 1)
    total = jnp.maximum(monotone, 0).sum(axis=-1)
    variance = ac[..., 0]
    valid = (x.max(-1) > x.min(-1)) & (variance > 0) & jnp.isfinite(variance)
    tau = 2 * total / jnp.where(valid, variance, 1.) - 1
    return mean, jnp.where(valid, n / jnp.maximum(tau, 1.), jnp.nan)


def trace_ess(traces):
    """Compute one ESS per trajectory, with NaN for constant or short series."""
    with jax.enable_x64(True):
        x = jnp.asarray(traces, dtype=jnp.float64)
        if not x.ndim or not x.shape[-1]:
            raise ValueError("traces must have a nonempty sample axis")
        return np.asarray(_moments(x)[1])


@jax.jit
def _covariance_tiles(B, sigma2, tiles):
    """Return only means and ESS, in the same order as the supplied tiles."""
    diag = jnp.arange(tiles.shape[-1])

    def one_tile(indices):
        rows, cols = indices
        left = B[:, rows, :].astype(jnp.float64)
        right = B[:, cols, :].astype(jnp.float64)
        cov = left @ right.swapaxes(1, 2)
        # Only diagonal tiles have any diagonal entries.
        noise = jnp.where(rows[0] == cols[0], sigma2[:, rows].astype(jnp.float64), 0.)
        cov = cov.at[:, diag, diag].add(noise)
        return _moments(jnp.moveaxis(cov, 0, -1))

    return jax.lax.map(one_tile, tiles)


def _summary(values):
    values = values[np.isfinite(values)]
    if not values.size:
        return dict.fromkeys(ESS_SUMMARY_KEYS, float("nan"))
    stats = [*np.quantile(values, [0, .25, .5, .75, 1]), values.mean(), values.std()]
    return dict(zip(ESS_SUMMARY_KEYS, map(float, stats), strict=True))


def _draw_arrays(B_samples, sigma2_samples):
    B, sigma2 = np.asarray(B_samples), np.asarray(sigma2_samples)
    if B.ndim != 3 or min(B.shape) < 1 or sigma2.shape != B.shape[:2]:
        raise ValueError("expected B (draws, p, H) and sigma2 (draws, p)")
    return B, sigma2


def _upper_triangle(B, sigma2, block_size):
    """Return row, column, posterior mean and ESS vectors in tile order."""
    n, p, _ = B.shape
    if block_size is None:
        # Bound a padded float64 FFT input tile to 64 MiB for the study.
        block_size = max(1, min(64, isqrt((1 << 23) // _fft_length(n))))
    if (isinstance(block_size, (bool, np.bool_))
            or not isinstance(block_size, (int, np.integer)) or block_size < 1):
        raise ValueError("block_size must be a positive integer")

    width = min(p, int(block_size))
    count = (p + width - 1) // width
    axis = np.arange(count * width, dtype=np.int32).reshape(count, width)
    i, j = np.triu_indices(count)
    tiles = np.stack((axis[i], axis[j]), axis=1)
    # Repeat an in-range index for the last partial tile. The mask below
    # uses the original coordinates and removes all padding and duplicates.
    with jax.enable_x64(True):
        means, ess = jax.device_get(_covariance_tiles(B, sigma2, np.minimum(tiles, p - 1)))
    rows, cols = np.broadcast_arrays(tiles[:, 0, :, None], tiles[:, 1, None, :])
    keep = (rows <= cols) & (cols < p)
    estimate = means[keep]
    if not np.isfinite(estimate).all():
        raise FloatingPointError("non-finite posterior covariance")
    return rows[keep], cols[keep], estimate, ess[keep]


def summarize_chain(B_samples, sigma2_samples, *, block_size=None):
    """Return the full posterior covariance mean and one ESS summary for §6.2.

    Every upper-triangle entry, including each diagonal, must have a valid
    ESS. A constant trace is an error here, so incomplete summaries cannot
    be used for Table 5.
    """
    B, sigma2 = _draw_arrays(B_samples, sigma2_samples)
    n, p, _ = B.shape
    if n < 4 or not np.isfinite(sigma2).all() or np.any(sigma2 <= 0):
        raise ValueError("expected at least four draws and positive finite noise variances")
    r, c, estimate, sizes = _upper_triangle(B, sigma2, block_size)
    valid = np.count_nonzero(np.isfinite(sizes) & (sizes > 0) & (sizes <= n))
    expected = p * (p + 1) // 2
    if sizes.size != expected or valid != expected:
        raise FloatingPointError(f"Valid covariance ESS for {valid} of {expected} entries")
    mean = np.empty((p, p), dtype=np.float64)
    mean[r, c] = mean[c, r] = estimate
    return mean, _summary(sizes)


def summarize_replication(B_samples, sigma2_samples, Sigma_true, *, block_size=None):
    """Partition upper-triangle ESS by true support and score the full covariance.

    Inputs have shapes (draws, p, H), (draws, p) and (p, p). The diagonal
    contributes once to the ESS population and once to the Frobenius norm.
    Off-diagonal entries contribute twice only to the Frobenius norm.
    """
    B, sigma2 = _draw_arrays(B_samples, sigma2_samples)
    p = B.shape[1]
    truth = np.asarray(Sigma_true, dtype=np.float64)
    if truth.shape != (p, p) or not np.isfinite(truth).all() or not np.allclose(truth, truth.T):
        raise ValueError("Sigma_true must be a finite, symmetric p by p matrix")
    norm = np.linalg.norm(truth, ord="fro")
    if not norm > 0:
        raise ValueError("relative error requires a nonzero Sigma_true")
    r, c, estimate, sizes = _upper_triangle(B, sigma2, block_size)
    target = truth[r, c]
    error_sq = np.square(estimate - target)
    error = np.sqrt(error_sq.sum() + error_sq[r != c].sum()) / norm
    return {
        "ess_nonzero": _summary(sizes[target != 0]),
        "ess_zero": _summary(sizes[target == 0]),
        "relative_covariance_error": float(error),
    }
