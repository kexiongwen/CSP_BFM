"""Section 6.1, scenario 2: sparse loadings and unequal noise variances."""

import numpy as np

from ._datasets import (
    K_TRUE, N, N_REPLICATIONS, generate_dataset, load_init_seeds, load_seeds,
    population_covariance,
)


P = 1000
TRUTH_SEED = 12

__all__ = [
    "N", "P", "K_TRUE", "TRUTH_SEED", "N_REPLICATIONS", "load_seeds",
    "load_init_seeds", "build_truth", "generate_dataset",
]


def build_truth():
    """Fix the population across all replications and both initializations."""
    rng = np.random.default_rng(TRUTH_SEED)
    mask = rng.binomial(1, 1 / 3, (P, K_TRUE))
    # Draw a magnitude at every position so the noise stream stays aligned.
    loadings = rng.random(mask.shape) * mask
    variances = rng.uniform(0.1, 1.0, P)
    return loadings, variances, population_covariance(loadings, variances)
