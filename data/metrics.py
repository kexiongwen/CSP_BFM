"""GSE3494 covariance diagnostics for Tables 5 and 6 of Section 6.2."""

import numpy as np

from simulation_studies import ESS


def chain_metrics(B, sigma2, sampling_sec, X_test):
    """Return nine table values and the float64 mean of the covariance draws.

    The ESS summary covers the whole upper triangle. Undefined entries
    (including constant traces) raise an error before a record is saved.
    """
    test = np.asarray(X_test, dtype=np.float64)
    if test.ndim != 2 or test.shape[0] < 2 or not np.isfinite(test).all():
        raise ValueError("Expected finite X_test with at least two rows")
    if np.ndim(B) != 3 or test.shape[1] != np.shape(B)[1]:
        raise ValueError("X_test and B must have the same number of variables")
    seconds = float(sampling_sec)
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError("sampling_sec must be finite and nonnegative")

    sigma_hat, ess = ESS.summarize_chain(B, sigma2)
    # Only the loss uses the test-set mean. Evaluate tr(Sigma_hat S_test)
    # from the centred rows without forming the p-by-p test covariance.
    m, p = test.shape
    centered = test - test.mean(axis=0)
    cross = np.sum((centered @ sigma_hat) * centered) / (m - 1)
    loss = (np.sum(sigma_hat**2) - 2 * cross) / p
    if not np.isfinite(loss):
        raise FloatingPointError("Non-finite held-out covariance loss")
    return dict(covariance_ess=ess, heldout_covariance_loss=float(loss),
                sampling_sec=seconds), sigma_hat


def discrepancy(left, right):
    """Symmetric relative Frobenius discrepancy between the two estimates."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size or b.shape != a.shape:
        raise ValueError("Expected two square covariance matrices of the same size")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Covariance estimates must be finite")
    scale = (np.linalg.norm(a, "fro") + np.linalg.norm(b, "fro")) / 2
    return float(np.linalg.norm(a - b, "fro") / scale) if scale else 0.0
