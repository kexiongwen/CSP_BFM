"""Section 6.1, scenario 1: five overlapping loading blocks."""

import numpy as np

from ._datasets import (
    K_TRUE, N, N_REPLICATIONS, generate_dataset, load_init_seeds, load_seeds,
    population_covariance,
)


P = 1956

__all__ = [
    "N", "P", "K_TRUE", "N_REPLICATIONS", "load_seeds", "load_init_seeds",
    "build_truth", "generate_dataset",
]


def build_truth():
    """Place 500 unit loadings per column, sharing 136 with its neighbor."""
    offsets = np.arange(P)[:, None] - 364 * np.arange(K_TRUE)
    loadings = ((offsets >= 0) & (offsets < 500)).astype(np.float64)
    variances = np.ones(P)
    return loadings, variances, population_covariance(loadings, variances)
