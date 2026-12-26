"""Common data and initialization streams for the Section 6.1 simulations."""

from pathlib import Path

import numpy as np


N = 100
K_TRUE = 5
N_REPLICATIONS = 50
_SEED_DIR = Path(__file__).resolve().parent


def _read_seeds(filename: str) -> list[int]:
    path = _SEED_DIR / filename
    seeds = [int(token) for token in path.read_text(encoding="ascii").split()]
    if len(seeds) != N_REPLICATIONS or len(set(seeds)) != N_REPLICATIONS:
        raise ValueError(f"{filename} must contain {N_REPLICATIONS} distinct seeds")
    if any(s < 0 or s >= 2**32 for s in seeds):
        raise ValueError(f"{filename} contains a seed outside the uint32 range")
    return seeds


def load_seeds() -> list[int]:
    """The same ordered seeds index datasets and Gibbs chains in both scenarios."""
    return _read_seeds("seed.txt")


def load_init_seeds() -> list[int]:
    """Initialization uses a separate seed at each replication index."""
    seeds = _read_seeds("init_seed.txt")
    if set(seeds).intersection(load_seeds()):
        raise ValueError("init_seed.txt and seed.txt must be disjoint")
    return seeds


def generate_dataset(seed, B_true, omega_true, n=N):
    """Reproduce one SRSR_GS dataset without drawing the other replications."""
    rng = np.random.default_rng(seed)
    # Draw all scores before the residuals, retaining float64 until fitting.
    scores = rng.standard_normal((n, B_true.shape[1]))
    observations = scores @ B_true.T
    observations += rng.standard_normal(observations.shape) * np.sqrt(omega_true)
    return observations


def population_covariance(loadings, variances):
    sigma = loadings @ loadings.T
    sigma[np.diag_indices_from(sigma)] += variances
    return sigma
