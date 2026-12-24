"""
B_sample.py  (JAX, single precision)

Loading-matrix step of the Gibbs sampler for the cumulative shrinkage
process factor model (Legramanti, Durante & Dunson, 2020, Section 3.2,
Algorithm 1, step 1): sample each row B_j (j = 1, ..., p) of the
loading matrix B (p x H) independently from its Gaussian full
conditional

    B_j | X_{.j}, eta, theta, sigma_j^2 ~ N_H(Lam_j^{-1} b_j, Lam_j^{-1}),

    Lam_j = eta eta^T / sigma_j^2 + diag(1/theta_1, ..., 1/theta_H),
    b_j   = eta X_{.j} / sigma_j^2.

Conventions (shared with the whole pipeline):
    D      : (H,) column prior STANDARD DEVIATIONS sqrt(theta_h) --
             exactly the first row of the (p, H) matrix returned by
             shrinkage().  Under the CSP prior the prior variance is
             shared by all rows within a column (theta_h), so D is a
             vector, unlike the elementwise (p, K) scales of the
             L_{1/2} model.
    eta    : (H, n) latent factor matrix, column i is eta_i (as
             returned by eta_sample.py), matching eta eta^T / eta X_{.j}.
    sigma2 : (p,) diagonal variances of Omega.
    return : (p, H) matrix, row j is the drawn B_j.

Write W = diag(d), A = eta^T W and v = sigma_j^2. The whitened
precision M_j = W Lam_j W = I + A^T A / v has the same eigenvectors
for all p rows. For n >= H a single thin SVD A = U diag(s) V^T gives

    B_j = W V [(s / (s^2 + v)) * (U^T X_{.j}) + sqrt(v / (s^2 + v)) * z_j].

The products inside the brackets are elementwise. The covariance is
W V diag(v / (s^2 + v)) V^T W = W M_j^{-1} W = Lam_j^{-1}, and the
mean is this same matrix times b_j.

For n < H the thin SVD omits prior noise in the null space. In that
case, or if the decomposition is unreliable, use M_j = L_j L_j^T and
draw W L_j^{-T} (L_j^{-1} W b_j + z_j). Both paths use one independent
standard normal z_j per row and avoid reciprocals of prior variances.
"""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsla

__all__ = ["B_sample"]

_F32 = jnp.float32


def B_sample(
    key: jax.Array,
    X: jax.Array,
    D: jax.Array,
    eta: jax.Array,
    sigma2: jax.Array,
) -> jax.Array:
    r"""One exact draw of the loading matrix B given (eta, D, sigma2).

    Parameters
    ----------
    key : jax.random.PRNGKey
    X : array-like, shape (n, p)
        Data matrix.
    D : array-like, shape (H,)
        Column prior standard deviations sqrt(theta_h) (any single row
        of the (p, H) matrix returned by shrinkage(); the broadcast
        form is accepted too).  Must be strictly positive (guaranteed by
        the shrinkage step: spike columns carry sqrt(theta_inf), slab
        columns a positive IG draw).
    eta : array-like, shape (H, n)
        Latent factors, column i is eta_i (output of eta_sample()).
    sigma2 : array-like, shape (p,)
        Diagonal variances sigma_j^2 of Omega (output of
        Sigma2_sample.py).  Floored at tiny ** 0.5 before use to
        limit the inverse variance in float32.

    Returns
    -------
    jnp.ndarray, shape (p, H), float32
        The drawn loading matrix; rows are independent across j.
    """
    X = jnp.asarray(X, dtype=_F32)
    D = jnp.asarray(D, dtype=_F32)
    eta = jnp.asarray(eta, dtype=_F32)
    sigma2 = jnp.asarray(sigma2, dtype=_F32)

    H = eta.shape[0]
    p = X.shape[1]
    d = D if D.ndim == 1 else D[0]                     # (H,)

    s2 = jnp.maximum(sigma2, jnp.finfo(_F32).tiny ** 0.5)
    z = jax.random.normal(key, (p, H), dtype=_F32)
    if X.shape[0] < H:
        return _cholesky_draw(X, d, eta, s2, z)
    return _svd_draw(X, d, eta, s2, z)


@jax.jit
def _svd_draw(X, d, eta, s2, z):
    """Share one right singular basis across all rows of the loadings."""
    # Decompose the design directly to avoid squaring its condition number.
    U, s, Vt = jnp.linalg.svd(eta.T * d, full_matrices=False)
    std = jnp.sqrt(s2)[:, None]
    # Avoid forming s**2 (overflow) or dividing by small singular values.
    scale = jnp.hypot(s, std)
    mean = (s / scale) * ((X.T @ U) / scale)

    # The same float32 rank criterion as the spectral initializer. A tiny
    # spurious singular value can pollute the mean when noise is small.
    # Never truncate directions or choose a path based on a random draw.
    tol = X.shape[0] * jnp.finfo(_F32).eps * s[0]
    reliable = ((s[-1] > tol) & jnp.isfinite(Vt).all()
                & jnp.isfinite(mean).all())
    return jax.lax.cond(
        reliable,
        lambda: ((mean + (std / scale) * z) @ Vt) * d,
        lambda: _cholesky_draw(X, d, eta, s2, z),
    )


def _cholesky_draw(X, d, eta, s2, z):
    """Batched whitened precision solve, including all H directions."""
    H = eta.shape[0]
    G = eta @ eta.T                                    # (H, H)
    M = (d[:, None] * d[None, :])[None, :, :] * (G / s2[:, None, None])
    M = M + jnp.eye(H, dtype=_F32)                     # M_j += I_H

    # Each batch member has one right-hand side W b_j.
    rhs = d[None, :] * ((eta @ X) / s2[None, :]).T     # (p, H)
    L = jnp.linalg.cholesky(M)                         # (p, H, H)
    y = jsla.solve_triangular(L, rhs[..., None], lower=True)
    gamma = jsla.solve_triangular(L, y + z[..., None], lower=True, trans="T")
    return d[None, :] * gamma[..., 0]
