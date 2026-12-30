"""Section 6.2 covariance diagnostics. Only scoring uses the fixed test set."""

import numpy as np


ESS_SUMMARY_KEYS = ("min", "q25", "median", "q75", "max", "mean", "sd")


def discrepancy(left, right):
    """Section 6.2 Dis, the full Frobenius distance between estimates divided by sqrt(p)."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size or b.shape != a.shape:
        raise ValueError("Expected two square covariance matrices of the same size")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Covariance estimates must be finite")
    return float(np.linalg.norm(a - b, "fro") / np.sqrt(len(a)))


def compute_heldout_covariance_loss(X_test, Sigma_hat) -> float:
    """Section 6.2 loss ||Sigma_hat - S_test||_F^2 / p, with test divisor m - 1."""
    X = np.asarray(X_test, dtype=np.float64)
    A = np.asarray(Sigma_hat, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
        raise ValueError("X_test must have at least two observations and one variable")
    p = X.shape[1]
    if A.shape != (p, p):
        raise ValueError(f"Expected Sigma_hat of shape {(p, p)}, got {A.shape}")
    if not (np.isfinite(A).all() and np.isfinite(X).all()):
        raise ValueError("X_test and Sigma_hat must be finite")
    # Centre at the test mean and square the difference directly to avoid cancellation.
    S_test = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
    residual = A - S_test
    return float(np.einsum("ij,ij->", residual, residual) / p)


def sample_covariance_loss(X_train, X_test):
    """The common sample-covariance benchmark uses training divisor n - 1."""
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError("Expected at least two training observations")
    return compute_heldout_covariance_loss(X_test, np.atleast_2d(np.cov(X, rowvar=False, ddof=1)))


def _upper_triangle(B, sigma2):
    """Use the local Section 6.1 block kernels without truth-based partitions."""
    from simulation_studies import ESS

    return ESS._upper_triangle(B, sigma2, block_size=None)


def chain_metrics(B, sigma2, sampling_sec, X_test):
    """Average BB' + diag(sigma2) draw by draw and summarize upper-triangle ESS."""
    B, noise = np.asarray(B), np.asarray(sigma2)
    if B.ndim != 3 or min(B.shape) < 1 or len(B) < 4 or B.shape[:2] != noise.shape:
        raise ValueError("Expected B (draws, p, K) and sigma2 (draws, p) with at least four draws")
    if not np.isfinite(B).all() or not np.isfinite(noise).all() or np.any(noise <= 0):
        raise ValueError("Expected finite loadings and positive finite noise variances")
    seconds = float(sampling_sec)
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("sampling_sec must be finite and nonnegative")
    p = B.shape[1]
    rows, cols, mean, ess = _upper_triangle(B, noise)
    if (len(ess) != p * (p + 1) // 2 or not np.isfinite(mean).all()
            or mean.dtype != np.float64 or ess.dtype != np.float64):
        raise ValueError("Expected float64 diagnostics for the full upper triangle")
    # An exactly constant covariance trace has undefined ESS. A numerical
    # failure on a varying trace must not silently remove it from Table 5.
    missing = np.flatnonzero(~np.isfinite(ess))
    for k in missing:
        i, j = rows[k], cols[k]
        trace = np.einsum("ij,ij->i", B[:, i], B[:, j], dtype=np.float64)
        if i == j:
            trace += noise[:, i]
        if not np.isnan(ess[k]) or not np.isfinite(trace).all() or np.ptp(trace) != 0:
            raise FloatingPointError("Undefined ESS for a nonconstant or non-finite trace")
    valid = ess[np.isfinite(ess)]
    if not valid.size or valid.min() <= 0 or valid.max() > len(B):
        raise FloatingPointError("Invalid covariance ESS")
    stats = [*np.quantile(valid, [0, .25, .5, .75, 1]), valid.mean(), valid.std(ddof=0)]
    estimate = np.empty((p, p), dtype=np.float64)
    estimate[rows, cols] = estimate[cols, rows] = mean
    return dict(covariance_ess=dict(zip(ESS_SUMMARY_KEYS, map(float, stats), strict=True)),
                constant_covariance_traces=int(missing.size),
                heldout_covariance_loss=compute_heldout_covariance_loss(X_test, estimate),
                sampling_sec=seconds), estimate
