"""
eta_sample.py  (JAX, single precision)

Latent-factor step of the Gibbs sampler for the cumulative shrinkage
process factor model (Legramanti, Durante & Dunson, 2020, Section 3.2,
Algorithm 1, step 3): sample the latent factors eta_i (i = 1, ..., n)
independently from their Gaussian full conditional

    eta_i | B, Omega, x_i ~ N_H(m_i, S),

    S   = (I_H + B^T Omega^{-1} B)^{-1},
    m_i = S B^T Omega^{-1} x_i.

Write C = B^T Omega^{-1/2} and factor the precision as
L L^T = I_H + C C^T.  With r_i = B^T Omega^{-1} x_i, draw

    eta_i = L^{-T} (L^{-1} r_i + z_i),   z_i ~ N(0, I_H).

The covariance is L^{-T} L^{-1} = S and the mean is S r_i.  All n
columns share the same factorization.  The only random array has
shape (H, n).

Orientation: the latent factors are returned as a (H, n) matrix whose
ith COLUMN is eta_i (transpose of the paper's n x H eta matrix); this
gives eta @ eta.T and eta @ X_{.j} without transposes in B_sample.py,
and B @ eta directly in Sigma2_sample.py.
"""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsla

__all__ = ["eta_sample"]

_F32 = jnp.float32


def eta_sample(
    key: jax.Array,
    X: jax.Array,
    B: jax.Array,
    sigma2: jax.Array,
) -> jax.Array:
    r"""One exact draw of all latent factors eta_i | B, Omega, x_i.

    Parameters
    ----------
    key : jax.random.PRNGKey
    X : array-like, shape (n, p)
        Data matrix.
    B : array-like, shape (p, H)
        Factor loading matrix at the current iteration.
    sigma2 : array-like, shape (p,)
        DIAGONAL VARIANCES sigma_j^2 of Omega.  Floored at
        tiny ** 0.5 (i.e. sigma_j >= tiny ** 0.25) before the square
        root.  This floor is approximately 1.1e-19 in float32.

    Returns
    -------
    jnp.ndarray, shape (H, n), float32
        Column i is one draw of eta_i | B, Omega, x_i; columns are
        independent across i.
    """
    X = jnp.asarray(X, dtype=_F32)
    B = jnp.asarray(B, dtype=_F32)
    sigma2 = jnp.asarray(sigma2, dtype=_F32)

    s = jnp.sqrt(jnp.maximum(sigma2, jnp.finfo(_F32).tiny ** 0.5))

    C = B.T / s                              # B^T Omega^{-1/2},  (H, p)
    Lam = C @ C.T
    Lam = Lam + jnp.eye(B.shape[1], dtype=_F32)      # Lam = C C^T + I_H

    # Scale the H x p loadings so X can enter the product directly.
    rhs = (C / s) @ X.T                      # B^T Omega^{-1} X^T, (H, n)
    L = jnp.linalg.cholesky(Lam)
    y = jsla.solve_triangular(L, rhs, lower=True)
    z = jax.random.normal(key, rhs.shape, dtype=_F32)
    return jsla.solve_triangular(L, y + z, lower=True, trans="T")
