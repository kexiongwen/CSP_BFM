"""
shrinkage.py  (JAX, single precision)

Shrinkage-parameter steps of the Gibbs sampler for the Bayesian factor
model with the cumulative shrinkage process (CSP) prior
(Legramanti, Durante & Dunson, 2020, "Bayesian cumulative shrinkage for
infinite factorizations", Section 3.2, Algorithm 1, steps 4-7).

Given the loading matrix B (p x H) and the stick-breaking weights
encoded by V, one call performs, in order:

    z_h | B, omega ~ Cat[ pr(z_h = l) proportional to
                          omega_l * N_p(B_.h; 0, theta_inf I)   l <= h
                          omega_l * t_{2a}(B_.h; 0, (b/a) I)    l > h ]
                                                                    (eq. 8)
    v_l | z ~ Be(1 + sum_h 1(z_h = l), alpha + sum_h 1(z_h > l)),
                                                              l = 1..H-1
    theta_h | z, B = theta_inf                         if z_h <= h  (spike)
                 ~ IG(a + p/2, b + 0.5 sum_j B_jh^2)    if z_h >  h  (slab)

Conventions (shared with the GS_LH_JAX reference pipeline):
    B      : (p, H) loading matrix; H is the truncation index of the
             paper (v_H = 1, at most H-1 active factors).
    V      : the driver carries H-1 log odds u_l = log(v_l/(1-v_l)).
             The last stick is fixed at one. The public block functions
             also accept length-H fractions with an ignored last entry.
             Set logit_sticks=True to keep the full logit representation.
    Z      : (H,) 0-based categorical draws, Z[h] = z_h - 1.  With
             h_idx = arange(H): column h is ACTIVE iff Z[h] > h_idx[h]
             (paper's z_h > h), and H* = sum(Z > h_idx).
    D      : (p, H) PRIOR STANDARD DEVIATIONS of the loadings:
             D[:, h] = sqrt(theta_h), i.e. exactly the `w` scales the
             GS_LH_JAX B_sample consumes (prior precision 1/D^2 --
             the paper's diag(theta)^{-1} in the B_j conditional).
    theta_inf : the paper's spike VARIANCE theta_infty (marginal
             B_jh | spike ~ N(0, theta_inf)); NOT a standard deviation.

Numerical design (everything must stay finite in float32):
    * the difference of two independent log-Gamma draws gives the
      log odds of a Beta draw without rounding a fraction to 0 or 1.
      Log stick fractions and complements follow from softplus.
    * a slab label uses weights relative to the remaining stick at h.
      Its potentially very small total mass enters the spike/slab odds
      separately, preserving relative weights within the tail.
    * the t marginal uses log1p(sum B^2 / (2 b)) -- the sum of squares
      of a shrunk column underflows the log's argument towards 0 and
      plain log(1 + x) would return plain 0 there;
    * the t log-normalizer `constant` (see make_log_t_constant) is
      computed on the HOST in float64: it contains lgamma(a + p/2),
      whose float32 error (~1e-3 at p ~ 1000) would otherwise shift
      the spike/slab odds;
    * theta enters as its SQUARE ROOT only: the raw precision 1/theta
      reaches 1/theta_inf ~ 20 on the spike and much more on tiny IG
      draws; the ill-conditioning is delegated to B_sample's whitened
      solver, which is built for it (M = I + PSD by construction).

Implementation: JAX-based, functional style; the module stays
un-jitted and is compiled inline into the driver's scan body.
"""

import math

import jax
import jax.numpy as jnp

__all__ = ["shrinkage", "z_logits", "make_log_t_constant"]

_F32 = jnp.float32
_EPS = jnp.finfo(_F32).eps


def make_log_t_constant(p: int, a_theta: float, b_theta: float) -> float:
    r"""Host-side (float64) log-normalizer of the slab marginal.

    The p-variate Student-t with nu = 2*a_theta degrees of freedom and
    scale matrix (b_theta / a_theta) I_p has log-density

        log t(x) = log G(a + p/2) - log G(a)
                   - (p/2) log(2 pi b)                        [constant]
                   - 0.5 (p + 2 a) log(1 + x'x / (2 b)),       [variable]

    where the a_theta of (nu pi)^{p/2} |Sigma|^{1/2} cancels against
    the scale: (2 a pi)^{p/2} (b/a)^{p/2} = (2 pi b)^{p/2}.  Pass the
    returned float as `constant` to z_logits / shrinkage.  It depends
    on p: recompute it whenever the problem size changes.
    """
    return (math.lgamma(a_theta + 0.5 * p) - math.lgamma(a_theta)
            - 0.5 * p * math.log(2.0 * math.pi * b_theta))


def _draw_stick_logits(key, a, b, H):
    """For independent unit-rate gammas X,Y, logit(X/(X+Y)) = log X - log Y."""
    key_a, key_b = jax.random.split(key)
    shape = (H - 1,)
    x = jax.random.loggamma(key_a, jnp.asarray(a, _F32), shape=shape, dtype=_F32)
    y = jax.random.loggamma(key_b, jnp.asarray(b, _F32), shape=shape, dtype=_F32)
    return x - y


def _stick_fractions(stick_logits):
    """Project to the legacy probability format only at an output boundary."""
    v = jnp.exp(-jax.nn.softplus(-stick_logits))
    return jnp.concatenate([v, jnp.zeros((1,), dtype=_F32)])


def _stick_log_weights(V, H, logit_sticks):
    """Log weights, log remaining masses, and conditional log weights in each tail."""
    V = jnp.asarray(V, dtype=_F32)
    expected = (H - 1,) if logit_sticks else (H,)
    if V.shape != expected:
        raise ValueError(f"expected V.shape={expected} for logit_sticks={logit_sticks}")
    if logit_sticks:
        log_v = -jax.nn.softplus(-V)
        log_rest = -jax.nn.softplus(V)
    else:
        # Preserve the legacy endpoint convention for callers supplying
        # rounded fractions. Leave every interior fraction unchanged.
        v = V[:-1]
        v = jnp.where(v <= 0, _EPS, jnp.where(v >= 1, 1.0 - _EPS, v))
        log_v, log_rest = jnp.log(v), jnp.log1p(-v)

    # v_H = 1 consumes the residual mass. No free terminal parameter.
    zero = jnp.zeros((1,), dtype=_F32)
    log_v = jnp.concatenate([log_v, zero])
    log_remaining = jnp.cumsum(log_rest)
    log_omega = log_v + jnp.concatenate([zero, log_remaining])

    # For l > h sum only h < m < l. Subtracting two long prefix sums
    # would erase differences after a stick with very large log odds.
    idx = jnp.arange(H - 1)
    after_h = jnp.where(idx[None, :] > idx[:, None], log_rest, 0.0)
    relative = jnp.pad(jnp.cumsum(after_h, axis=1), ((0, 0), (1, 0)))
    return log_omega, log_remaining, relative + log_v


def z_logits(
    B: jax.Array,
    V: jax.Array,
    a_theta: float,
    b_theta: float,
    theta_inf: float,
    constant: float,
    *,
    logit_sticks: bool = False,
) -> jax.Array:
    r"""(H, H) unnormalized log-weights of the categorical for z (eq. 8).

    V contains H stick fractions with a final placeholder by default.
    Set logit_sticks=True for H-1 free stick logits. Under jax.jit this
    option must be static. Up to a row-wise shift, the entries are

        logits[h, l] = log omega_l + log d_h(l),

        log d_h(l) = log N_p(B_.h; 0, theta_inf I)   if l <= h,
                     log t_{2a}(B_.h; 0, (b/a) I)    if l >  h,

    with BOTH marginal log-densities indexed by the ROW h: eq. (8)
    evaluates the spike and slab marginals at lambda_h, the hth column
    of B. The row shift leaves normalized probabilities unchanged.
    All labels for the terminal column select the spike, so its logits
    are exactly the log stick weights.
    Feed the result to jax.random.categorical(., axis=1); no
    normalization or stabilization is needed on the caller's side.
    """
    B = jnp.asarray(B, dtype=_F32)
    ssq = jnp.sum(B * B, axis=0)
    return _z_logits_from_ssq(ssq, B.shape[0], V, a_theta, b_theta,
                              theta_inf, constant, logit_sticks)


def _z_logits_from_ssq(ssq, p, V, a_theta, b_theta, theta_inf, constant,
                       logit_sticks):
    """Compute centered logits from the shared column sums of squares."""
    H = ssq.shape[0]
    log_omega, log_remaining, tail = _stick_log_weights(V, H, logit_sticks)
    # The terminal label is still random and contributes to the stick counts.
    # Its common spike density cancels even if it would overflow in float32.
    ssq = ssq[:-1]

    log_n_const = -0.5 * p * jnp.log(2.0 * jnp.pi * theta_inf)
    log_t = (constant
             - 0.5 * (p + 2.0 * a_theta) * jnp.log1p(ssq / (2.0 * b_theta)))

    # For l > h, log omega_l = log_remaining[h] + tail[h,l]. Center
    # log N and log t + log_remaining before adding within-group weights.
    delta = (ssq / (2.0 * theta_inf) + log_remaining) + (log_t - log_n_const)
    spike = log_omega + jnp.minimum(-delta, 0.0)[:, None]
    slab = tail + jnp.minimum(delta, 0.0)[:, None]
    logits = jnp.where(jnp.arange(H) <= jnp.arange(H - 1)[:, None], spike, slab)
    return jnp.concatenate([logits, log_omega[None, :]], axis=0)


def _slab_variances(key, B, a_theta, b_theta):
    """Draw the inverse-gamma conditional for each supplied loading column."""
    ssq = jnp.sum(B * B, axis=0)
    return _slab_variances_from_ssq(key, ssq, B.shape[0], a_theta, b_theta)


def _slab_variances_from_ssq(key, ssq, p, a_theta, b_theta):
    rate = b_theta + 0.5 * ssq
    return rate / jax.random.gamma(key, a_theta + 0.5 * p,
                                   shape=ssq.shape, dtype=_F32)


def shrinkage(
    key: jax.Array,
    B: jax.Array,
    V: jax.Array,
    alpha: float,
    a_theta: float,
    b_theta: float,
    theta_inf: float,
    constant: float,
    *,
    logit_sticks: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""One draw of (D, V_new, Z) -- Algorithm 1 steps 4-7.

    Parameters
    ----------
    key : jax.random.PRNGKey
    B : array-like, shape (p, H)
        Loading matrix at the current sweep (H >= 2; the H = 1 model
        has no random stick and is rejected by the driver).
    V : array-like, shape (H,) or (H-1,)
        Previous stick fractions with V[-1] ignored, or the free log
        odds if logit_sticks=True. In fraction mode, endpoints 0 and
        1 are interpreted as eps and 1-eps for backwards compatibility.
    alpha : float
        CSP concentration; prior expected number of active factors.
        Enters only the Beta rate of the v update.
    a_theta, b_theta : float
        IG(a_theta, b_theta) slab of the spike-and-slab prior on
        theta_h.  a_theta > 1 is required by the paper's Theorem 2
        (finite E(theta_h)); check at the driver level.
    theta_inf : float
        Spike VARIANCE theta_infty (paper's default 0.05).
    constant : float
        Host-precomputed t log-normalizer, see make_log_t_constant.
    logit_sticks : bool, default False
        Use H-1 log odds for both input and output. This is the driver's
        representation. Keep this option static under jax.jit.

    Returns
    -------
    D : jnp.ndarray, (p, H), float32
        Prior standard deviations sqrt(theta_h) per column, broadcast
        across rows (feed to B_sample as the `D` scales).
    V_new : jnp.ndarray, (H,) or (H-1,), float32
        Fresh stick: v_l ~ Be(1 + #{z=l}, alpha + #{z>l}) for
        l = 1..H-1, in the same representation as V. Fraction mode
        appends a zero placeholder and may round to 0 or 1. Use
        logit_sticks=True to carry extreme sticks between sweeps.
    Z : jnp.ndarray, (H,), int32
        0-based z draws.  Column h is active iff Z[h] > h; the number
        of active factors is H* = sum(Z > arange(H)) -- collect it per
        sweep for the posterior E(H* | y).
    """
    B = jnp.asarray(B, dtype=_F32)
    p, H = B.shape
    h_idx = jnp.arange(H)

    key_z, key_v, key_t = jax.random.split(key, 3)

    # ---- step 4: z_h | B, omega  (eq. 8) ------------------------------------
    ssq = jnp.sum(B * B, axis=0)
    logits = _z_logits_from_ssq(ssq, p, V, a_theta, b_theta, theta_inf, constant,
                                logit_sticks)
    Z = jax.random.categorical(key_z, logits, axis=1).astype(jnp.int32)

    # ---- step 5: v_l | z  (conjugate Beta), l = 1..H-1 ----------------------
    counts = (Z[:, None] == h_idx[None, :]).sum(0)   # #{z_h = l},   (H,)
    gt = H - jnp.cumsum(counts)                      # #{z_h > l},   (H,)
    u = _draw_stick_logits(key_v, 1.0 + counts[:-1], alpha + gt[:-1], H)
    V_new = u if logit_sticks else _stick_fractions(u)

    # ---- step 7: theta_h | z, B -- spike at theta_inf, slab IG --------------
    # All H columns are drawn (fixed shapes under jit); the where() then
    # keeps sqrt(theta_inf) on the spiked ones.  theta = rate / g with
    # g ~ Ga(shape, 1) is the reciprocal-gamma identity for the IG draw.
    active = Z > h_idx                               # slab: z_h > h
    theta = _slab_variances_from_ssq(key_t, ssq, p, a_theta, b_theta)
    col_std = jnp.where(active, jnp.sqrt(theta), jnp.sqrt(theta_inf))

    return jnp.broadcast_to(col_std, (p, H)), V_new, Z
