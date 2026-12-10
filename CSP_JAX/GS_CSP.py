"""
GS_CSP.py  (JAX, single precision)

Gibbs sampler driver for the Bayesian factor model with the cumulative
shrinkage process prior (Legramanti, Durante & Dunson, 2020, "Bayesian
cumulative shrinkage for infinite factorizations", Sections 3.1-3.2).

Model:
    x_i = B eta_i + eps_i,
    eta_i ~ N_H(0, I_H),
    eps_i ~ N_p(0, Omega),  Omega = diag(sigma_1^2, ..., sigma_p^2).

Prior (eq. 6 of the paper):
    (lambda_jh | theta_h) ~ N(0, theta_h),
    (theta_h | pi_h) ~ (1 - pi_h) IG(a_theta, b_theta) + pi_h delta_theta_inf,
    pi_h = sum_{l<=h} omega_l,  omega_l = v_l prod_{m<l} (1 - v_m),
    v_l ~ Be(1, alpha) iid,  v_H = 1 (truncation),  sigma_j^2 ~ IG(a_sigma, b_sigma).

One sweep follows Algorithm 1 and the authors' R implementation:

    1. B_sample      : loadings given previous scores and variances
    2. sigma2_sample : noise variances given new loadings and previous scores
    3. eta_sample    : scores given new loadings and noise variances
    4. shrinkage     : allocations given new loadings and previous weights,
                       followed by stick updates and column variances

H* counts the slab allocations sampled from the loadings of the same sweep.
The final scores, column scales and stick come from the last completed sweep.

This is Algorithm 1 of the paper (fixed truncation H).  Algorithm 2
(adaptive tuning of H) is not ported; with the paper's default alpha
= 5, redundant columns are spiked automatically and a conservative H
is typically enough (see Section 3.3 and Table 1 of the paper).

JAX engineering (ported from GS_LH_JAX):
* Single precision (float32) throughout: X is coerced on entry and
  every module derives its dtype from it.
* Official and all prior-based starts use `init_seed` independently
  of the sweep seed. Spectral-varimax uses `init_seed` for surplus
  columns and a separate child of the Gibbs key for its initial
  conditional draws.
* The chain is executed as jax.lax.scan over the sweep keys, in
  chunks of at most _CHUNK sweeps (bounded by a device-memory cap):
  each chunk is ONE compiled XLA While loop with no Python dispatch
  or host synchronization inside; between chunks the draws are copied
  to the host (progress reports, finiteness audit).  Two compiled
  runners are used -- burn-in (advances only) and collecting -- and
  are compiled ahead of time via lower().compile(), so no compilation
  is counted in runtime_sec.  Compilation is cached per distinct
  chunk length across calls.
* Posterior draws are stored on the host and returned as numpy
  arrays.  Every chunk is audited for finiteness: all sampled systems
  are I + PSD by construction, so a non-finite state signals a
  numerical anomaly outside the guarded range and fails loudly.

Implementation: JAX-based, functional style.
"""

import os
import time
import warnings
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .B_sample import B_sample
from .eta_sample import eta_sample
from .shrinkage import _log_omega, make_log_t_constant, shrinkage
from .Sigma2_sample import sigma2_sample
from ._spectral import spectral_seeds

__all__ = ["GS_CSP"]

_F32 = jnp.float32
_EPS = jnp.finfo(_F32).eps
_PRIOR_STARTS = ("prior", "prior_mean_variance", "prior_mean_precision")
_INITIALIZATIONS = ("official", *_PRIOR_STARTS, "spectral_varimax")

# Sweeps per lax.scan chunk (see _chunk_sizes): bounds device-side
# draw storage per chunk and gives one progress report / finiteness
# audit per chunk.
_CHUNK = 500
# Cap on device-side collected draws per chunk, in bytes.
_CHUNK_BYTES = 256 * 2 ** 20


class _State(NamedTuple):
    B: jax.Array       # (p, H)
    sigma2: jax.Array  # (p,)
    eta: jax.Array     # (H, n)
    D: jax.Array       # (H,) column standard deviations
    V: jax.Array       # (H,) stick fractions; last is a placeholder
    Z: jax.Array       # (H,) zero-based labels, or -1 before the first allocation


def _initial_stick(key, H, alpha):
    """Draw a truncated CSP stick; the last weight is the remaining mass."""
    v = jax.random.beta(key, 1.0, alpha, shape=(H - 1,), dtype=_F32)
    return jnp.concatenate([jnp.clip(v, _EPS, 1.0 - _EPS), jnp.zeros((1,), _F32)])


def _initialization_key(init_seed):
    if (isinstance(init_seed, (bool, np.bool_))
            or not isinstance(init_seed, Integral) or init_seed < 0):
        raise ValueError(f"init_seed must be a nonnegative integer, got {init_seed!r}")
    # SeedSequence consumes all bits of the seed. A separate namespace keeps
    # this stream independent of the sweep keys even when the seed values match.
    seed_sequence = np.random.SeedSequence(int(init_seed), spawn_key=(0x43535049,))
    seed_words = seed_sequence.generate_state(2)
    return jax.random.fold_in(jax.random.PRNGKey(seed_words[0]), seed_words[1])


def _official_initial_state(X, H, init_seed):
    """Authors' R starting values at the caller's fixed truncation."""
    n, p = X.shape
    k_B, k_eta = jax.random.split(_initialization_key(init_seed))
    # With weights 1/H, split l takes 1/(H-l+1) of the remaining stick
    # (one-based l). _log_omega assigns the entire residual to the last label.
    v = 1.0 / jnp.arange(H, 1, -1, dtype=_F32)
    state = _State(
        B=jax.random.normal(k_B, (p, H), dtype=_F32),
        sigma2=jnp.ones((p,), dtype=_F32),
        eta=jax.random.normal(k_eta, (H, n), dtype=_F32),
        D=jnp.ones((H,), dtype=_F32),
        V=jnp.concatenate([v, jnp.zeros((1,), dtype=_F32)]),
        Z=jnp.full((H,), H - 1, dtype=jnp.int32),
    )
    info = {"method": "official", "seed": int(init_seed), "initial_active_factors": H - 1}
    return state, info


def _prior_masses(H, alpha):
    """Marginal spike and slab probabilities for the first H-1 columns."""
    # For one-based h < H, q_h = P(z_h > h) = (alpha / (1 + alpha))**h.
    # Host float64 and expm1 preserve the small spike mass for large alpha.
    h = np.arange(1, H, dtype=np.float64)
    log_q = -h * np.log1p(1.0 / float(alpha))
    return -np.expm1(log_q), np.exp(log_q)


def _initial_column_scales(variances, theta_inf, method):
    """Append the forced final spike and check scales in sampler precision."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        theta = np.empty(variances.size + 1, dtype=np.float32)
        theta[:-1] = variances
        theta[-1] = theta_inf  # the last stick consumes all remaining mass
    if not np.all(np.isfinite(theta) & (theta >= np.finfo(np.float32).tiny)):
        raise FloatingPointError(
            f"{method} requires finite positive normal float32 column variances"
        )
    return jnp.sqrt(jnp.asarray(theta))


def _prior_mean_variance_scales(H, alpha, a_theta, b_theta, theta_inf):
    """Initial loading standard deviations D_h = sqrt(E[theta_h])."""
    if a_theta <= 1.0:
        raise ValueError("prior_mean_variance requires a_theta > 1 for a finite slab mean")
    spike, slab = _prior_masses(H, alpha)
    slab_mean = float(b_theta) / (float(a_theta) - 1.0)
    variances = spike * float(theta_inf) + slab * slab_mean
    return _initial_column_scales(variances, theta_inf, "prior_mean_variance")


def _prior_mean_precision_scales(H, alpha, a_theta, b_theta, theta_inf):
    """Initial loading standard deviations D_h = E[1/theta_h]**(-1/2)."""
    spike, slab = _prior_masses(H, alpha)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        precision = spike / float(theta_inf) + slab * (float(a_theta) / float(b_theta))
        variances = 1.0 / precision
    return _initial_column_scales(variances, theta_inf, "prior_mean_precision")


def _prior_initial_state(X, H, alpha, a_theta, b_theta, theta_inf,
                         a_sigma, b_sigma, init_seed, *, method="prior"):
    """Draw prior scores, sticks and noise, with sampled or fixed column scales."""
    key = _initialization_key(init_seed)
    # Keep matching random streams across starts at the same init_seed.
    k_eta, k_v, k_z, k_theta, k_sigma2, k_B = jax.random.split(key, 6)

    n, p = X.shape
    if method == "prior_mean_variance":
        D = _prior_mean_variance_scales(H, alpha, a_theta, b_theta, theta_inf)
        # Mean of each Beta(1, alpha) fraction. _log_omega assigns the
        # remaining mass to the final label and ignores the zero placeholder.
        v = jnp.full((H - 1,), 1.0 / (1.0 + float(alpha)), dtype=_F32)
        V = jnp.concatenate([v, jnp.zeros((1,), dtype=_F32)])
    elif method == "prior_mean_precision":
        V = _initial_stick(k_v, H, alpha)
        D = _prior_mean_precision_scales(H, alpha, a_theta, b_theta, theta_inf)
    elif method == "prior":
        V = _initial_stick(k_v, H, alpha)
        z = jax.random.categorical(k_z, _log_omega(V), shape=(H,)).astype(jnp.int32)
        active = z > jnp.arange(H)
        slab = b_theta / jax.random.gamma(k_theta, a_theta, (H,), dtype=_F32)
        D = jnp.sqrt(jnp.where(active, slab, theta_inf))
    else:
        raise ValueError(f"unknown prior initialization {method!r}")

    eta = jax.random.normal(k_eta, (H, n), dtype=_F32)
    sigma2 = b_sigma / jax.random.gamma(k_sigma2, a_sigma, (p,), dtype=_F32)
    valid_D = jnp.all(jnp.isfinite(D) & (D > 0))
    valid_sigma2 = jnp.all(jnp.isfinite(sigma2) & (sigma2 > 0))
    if not bool(jnp.isfinite(V).all() & valid_D & valid_sigma2):
        raise FloatingPointError(
            "prior initialization produced an invalid stick or variance in float32"
        )

    if method != "prior":
        # Both prior means integrate out the labels. _sweep overwrites Z
        # and B before reading either, so neither needs an initial draw.
        z = jnp.full((H,), -1, dtype=jnp.int32)
        B = jnp.zeros((p, H), dtype=_F32)
        info = {
            "method": method,
            "seed": int(init_seed),
            "initial_column_std": np.asarray(D).tolist(),
        }
    else:
        B = B_sample(k_B, X, D, eta, sigma2)
        if not bool(jnp.isfinite(B).all()):
            raise FloatingPointError(
                "prior initialization produced non-finite conditional loadings in float32"
            )
        info = {
            "method": "prior",
            "seed": int(init_seed),
            "initial_active_factors": int(active.sum()),
        }
    return _State(B, sigma2, eta, D, V, z), info


def _sweep(state, key, X, alpha, a_theta, b_theta, theta_inf, constant,
           a_sigma, b_sigma):
    """One full Gibbs sweep in the authors' order.

    Scalar hyperparameters are traced, so changing them does not
    trigger recompilation.  This stays UN-jitted: it is compiled
    inline into the scan runners below.
    """
    k_B, k_s2, k_eta, k_sh = jax.random.split(key, 4)
    B = B_sample(k_B, X, state.D, state.eta, state.sigma2)
    sigma2 = sigma2_sample(k_s2, X, B, state.eta, a_sigma, b_sigma)
    eta = eta_sample(k_eta, X, B, sigma2)
    D, V, Z = shrinkage(k_sh, B, state.V, alpha, a_theta, b_theta, theta_inf,
                        constant)
    h_star = (Z > jnp.arange(Z.shape[0])).sum()
    return _State(B, sigma2, eta, D[0], V, Z), (B, sigma2, h_star)


def _run_burn_impl(state, keys, X, alpha, a_theta, b_theta, theta_inf,
                   constant, a_sigma, b_sigma):
    """Advance the chain over a chunk of burn-in keys, collecting
    nothing.  Returns only the final state."""
    def f(state, k):
        state, _ = _sweep(state, k, X, alpha, a_theta, b_theta, theta_inf,
                          constant, a_sigma, b_sigma)
        return state, None

    state, _ = jax.lax.scan(f, state, keys)
    return state


def _run_keep_impl(state, keys, X, alpha, a_theta, b_theta, theta_inf,
                   constant, a_sigma, b_sigma):
    """Advance the chain over a chunk of keys, collecting
    (B, sigma2, H_star) of every sweep."""
    def f(state, k):
        state, draws = _sweep(state, k, X, alpha, a_theta, b_theta,
                              theta_inf, constant, a_sigma, b_sigma)
        return state, draws

    return jax.lax.scan(f, state, keys)


_run_burn = jax.jit(_run_burn_impl)
_run_keep = jax.jit(_run_keep_impl)


def _chunk_sizes(total: int, p: int, H: int) -> list[int]:
    """Split `total` sweeps into chunk lengths bounded by _CHUNK and by
    the per-chunk device memory cap _CHUNK_BYTES (the collecting
    runner stores p*H + p floats and one int per sweep)."""
    per_sweep = (p * H + p) * 4 + 4
    chunk = max(1, min(_CHUNK, _CHUNK_BYTES // max(per_sweep, 1)))
    sizes, left = [], total
    while left > 0:
        sizes.append(min(chunk, left))
        left -= sizes[-1]
    return sizes


def _audit_host(arrs: tuple[np.ndarray, ...], upto: int) -> None:
    """Finiteness audit of one host-side chunk.

    All sampled systems are I + PSD by construction and the stick V is
    clamped to (0, 1) by shrinkage, so a non-finite state signals a
    numerical anomaly OUTSIDE the guarded range; fail loudly rather
    than silently contaminating the chain.
    """
    if not all(np.isfinite(a).all() for a in arrs):
        raise FloatingPointError(
            f"non-finite sampler state detected in the chunk ending "
            f"at sweep {upto}; the chain is numerically contaminated and "
            "must be discarded. This should not happen (all systems are "
            "I + PSD by construction) -- please report the data and "
            "hyperparameters."
        )


def GS_CSP(
    X: jax.Array,
    H: int,
    alpha: float = 5.0,
    a_theta: float = 2.0,
    b_theta: float = 2.0,
    theta_inf: float = 0.05,
    a_sigma: float = 1.0,
    b_sigma: float = 0.3,
    n_iter: int = 20000,
    burn_in: int = 10000,
    thin: int = 10,
    seed: int | None = None,
    verbose: bool = True,
    init_seed: int = 2026,
    initialization: str = "official",
) -> dict:
    r"""Gibbs sampler for the Bayesian factor model with the cumulative
    shrinkage process prior (JAX, float32).

    Runs n_iter sweeps of Algorithm 1 on the model truncated at H
    columns (v_H = 1), each sweep updating (all exact full
    conditionals):

        1. B      ~ pi(B | eta, sigma2, D, X)             [B_sample]
        2. sigma2 ~ pi(sigma2 | B, eta, X)                [sigma2_sample]
        3. eta    ~ pi(eta | B, sigma2, X)                [eta_sample]
        4. z given B and V; v given z; theta given z and B [shrinkage]

    Parameters
    ----------
    X : array-like, shape (n, p)
        Column-centered data matrix, coerced to float32.  It must be
        finite, with n >= 2 and p >= 1. The spectral-varimax option
        additionally requires nonzero variation in every column after
        coercion and at least one resolved singular direction.
    H : int
        Truncation index of the loading matrix (number of columns);
        integer >= 2.  At most H - 1 factors can be active, since the
        Hth column is spiked by construction; the paper's conservative
        choice is H = p + 1, but substantially fewer columns are
        typically enough (Section 3.3); H > p + 1 issues a
        RuntimeWarning.  E(pi_H) via eq. (2) of the paper can be
        monitored to check that H is large enough.
    alpha : float, default 5.0
        CSP concentration parameter (must be > 0): the prior expected
        number of active factors in the infinite process, before
        truncation.  The paper used 5.
    a_theta, b_theta : float
        IG(a_theta, b_theta) slab of the spike-and-slab prior on
        theta_h.  a_theta > 1 is required by the paper's Theorem 2
        (finite E(theta_h), full prior support for Omega). Values at or
        below 1 raise ValueError for prior_mean_variance and issue a
        RuntimeWarning for other starts. Paper default a_theta = b_theta = 2.
    theta_inf : float
        Spike variance theta_infty (NOT a standard deviation): the
        marginal of the loadings on a spiked column is
        N(0, theta_inf).  Small but strictly positive; paper default
        0.05.
    a_sigma, b_sigma : float
        Inverse-gamma hyperparameters of sigma_j^2; both > 0.
        Defaults (1, 0.3), following the paper's simulations
        (Bhattacharya & Dunson, 2011).
    n_iter, burn_in, thin : int
        Total sweeps, discarded initial sweeps, and keep-every-thin.
        Defaults are 20000, 10000 and 10, retaining 1000 draws.
    seed : int or None
        Seed for jax.random.PRNGKey.  None draws a random seed.  With
        fixed initialization, the same seed (on the same backend)
        reproduces the chain bit-exactly, including eta_last / D_last /
        V_last.
    verbose : bool
        Print progress about every 10% of the sweeps (reports are
        emitted at chunk boundaries, so small runs print less often).
    init_seed : nonnegative int, default 2026
        Controls the official and all prior-based starts independently of the
        Gibbs seed. Under "spectral_varimax", controls only surplus loading columns.
    initialization : str, default "official"
        Select "official", "prior", "prior_mean_variance", "prior_mean_precision"
        or "spectral_varimax" for the state before the first Gibbs sweep.

    Returns
    -------
    dict with keys
        "B"       : (S, p, H) kept loading matrices, numpy float32 on
                    the host, S = (n_iter - burn_in) // thin;
        "sigma2"  : (S, p) kept variance vectors, likewise;
        "H_star"  : (S,) number of active factors per kept draw
                    (sum of z_h > h) based on the same sweep's loadings;
        "eta_last": (H, n) latent factors of the last completed sweep,
                    even when thinning skips that sweep;
        "D_last"  : (p, H) prior stds sqrt(theta_h) from the final
                    state;
        "V_last"  : (H,) final stick (placeholder 0 last);
        "H_star_last" : int, active factors at the final state;
        "seed"    : the seed actually used;
        "initialization_method" : selected initialization method;
        "initialization_info" : method and initialization seed, plus
                    initial_active_factors for official/prior, initial_column_std
                    for the two prior mean starts, or rank, tail, ordering and
                    rotation for the spectral start;
        "runtime_sec" : wall-clock seconds of the scan loop (excludes
                    the ahead-of-time JIT compilation).

    The official start draws independent standard normal loadings and scores,
    sets noise and column variances to one, gives all H labels equal weight,
    and assigns every column the last label. Its initial active count is H-1.
    Initialization is excluded from the sweep count.

    The prior start draws standard normal scores, then a CSP stick, labels
    given its weights, column variances given the labels, and independent
    inverse-gamma noise variances. B is sampled conditional on X and those
    draws. Its scores, stick and variances carry into the first sweep.

    Both prior mean starts use the same scores and noise variances as prior.
    The prior_mean_variance start sets the loading scales to sqrt(E[theta_h])
    and the first H-1 stick fractions to 1/(1+alpha). The prior_mean_precision
    start uses E[1/theta_h]**(-1/2) and the same random stick as prior.
    Both fix the last scale at sqrt(theta_inf) and first draw labels in sweep one.

    The spectral alternative initializes B by SVD and varimax and uses
    the residual second moments with a five-percent floor for sigma_j^2.
    It samples initial scores and shrinkage parameters conditional on these
    loadings, so the first loading update uses the spectral starting point.

    Numerical safety: all sampled systems are I + PSD by construction;
    the stick is clamped to (eps, 1 - eps) inside shrinkage; every
    chunk is audited for finiteness on the host and a non-finite
    state raises FloatingPointError.

    Memory note: the B chain costs S*p*H*4 bytes on the host -- use
    thinning for large p.
    """
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little")
    key = jax.random.PRNGKey(seed)

    # single precision throughout: every module derives dtype from X
    X = jnp.asarray(X, dtype=_F32)
    # reject non-finite data up front (also catches float64 entries that
    # overflow to +-inf under the float32 coercion): a contaminated chain
    # would otherwise only surface at the per-chunk finiteness audit with
    # a message meant for internal numerical anomalies
    if not bool(jnp.isfinite(X).all()):
        raise ValueError(
            "X contains NaN or infinite values; the factor model requires "
            "finite data"
        )

    # ---- hyperparameter validation ----------------------------------------
    # integral floats (H = 10.0) are coerced; fractional, inf or NaN H
    # are rejected (is_integer() is False for non-finite values, so the
    # int() conversion below can never raise OverflowError).
    if not float(H).is_integer() or H < 2:
        raise ValueError(f"H must be an integer >= 2, got {H}")
    H = int(H)
    for name, val in (("n_iter", n_iter), ("burn_in", burn_in),
                      ("thin", thin)):
        if not float(val).is_integer():
            raise ValueError(f"{name} must be an integer, got {val}")
    n_iter, burn_in, thin = int(n_iter), int(burn_in), int(thin)
    for name, val in (("alpha", alpha), ("a_theta", a_theta),
                      ("b_theta", b_theta), ("theta_inf", theta_inf),
                      ("a_sigma", a_sigma), ("b_sigma", b_sigma)):
        if not np.isfinite(val) or not val > 0:  # rejects NaN and +-inf
            raise ValueError(
                f"{name} must be finite and > 0, got {name} = {val}")
    if not isinstance(initialization, str) or initialization not in _INITIALIZATIONS:
        raise ValueError(
            f"initialization must be one of {_INITIALIZATIONS}, got {initialization!r}"
        )
    # The variance start enforces a finite slab mean in its scale helper.
    if a_theta <= 1.0 and initialization != "prior_mean_variance":
        warnings.warn(
            f"a_theta = {a_theta} violates the condition a_theta > 1 of "
            "the paper's Theorem 2 (E(theta_h) < inf, full prior support "
            "for Omega): the asymptotic theory need not apply, although "
            "the sampler on the H-truncated model remains valid",
            RuntimeWarning,
        )

    if not 0 <= burn_in < n_iter:
        raise ValueError(f"need 0 <= burn_in < n_iter, got {burn_in}/{n_iter}")
    if thin < 1:
        raise ValueError(f"thin must be >= 1, got {thin}")
    if (n_iter - burn_in) // thin == 0:
        raise ValueError(
            f"no draws would be kept: (n_iter - burn_in) // thin = "
            f"({n_iter} - {burn_in}) // {thin} = 0; reduce thin or burn_in"
        )

    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {tuple(X.shape)}")
    n, p = X.shape
    if n < 2 or p < 1:
        raise ValueError(f"X requires n >= 2 and p >= 1, got shape {tuple(X.shape)}")
    if H > p + 1:
        warnings.warn(
            f"H = {H} exceeds p + 1 = {p + 1}: at most H - 1 factors can be "
            "active and the paper (Section 3.3) recommends a conservative "
            "H <= p + 1; larger truncations add spike columns that cost "
            "computation without adding representational power",
            RuntimeWarning,
            stacklevel=2,
        )

    # host-side float64 t log-normalizer for the z-step (see shrinkage)
    constant = make_log_t_constant(p, a_theta, b_theta)

    # Reserve a child for the spectral start outside the sweep stream.
    keys_all = jax.random.split(key, n_iter + 1)
    keys, key_init = keys_all[:n_iter], keys_all[n_iter]

    # ---- initialize ---------------------------------------------------------
    if initialization == "official":
        state, initialization_info = _official_initial_state(X, H, init_seed)
    elif initialization in _PRIOR_STARTS:
        state, initialization_info = _prior_initial_state(
            X, H, alpha, a_theta, b_theta, theta_inf, a_sigma, b_sigma, init_seed,
            method=initialization,
        )
    else:
        B_seed, sigma2_seed, initialization_info = spectral_seeds(X, H, seed=init_seed)
        B = jnp.asarray(B_seed, dtype=_F32)
        sigma2 = jnp.asarray(sigma2_seed, dtype=_F32)
        k_v, k_eta, k_sh = jax.random.split(key_init, 3)
        eta = eta_sample(k_eta, X, B, sigma2)
        D, V, Z = shrinkage(
            k_sh, B, _initial_stick(k_v, H, alpha),
            alpha, a_theta, b_theta, theta_inf, constant,
        )
        state = _State(B, sigma2, eta, D[0], V, Z)

    n_keep = (n_iter - burn_in) // thin
    args = (X, alpha, a_theta, b_theta, theta_inf, constant, a_sigma, b_sigma)

    # ---- ahead-of-time compilation (not timed) ------------------------------
    # One compilation per DISTINCT chunk length per runner: lower() traces
    # only shapes, so WHICH key slice is fed to it is irrelevant -- iterate
    # the distinct lengths in sorted order and point each at the leading
    # slice of its phase (compile() warms the jit cache for that length;
    # the run loops below then hit it with their real slices).
    burn_sizes = _chunk_sizes(burn_in, p, H)
    keep_sizes = _chunk_sizes(n_iter - burn_in, p, H)
    for c in sorted(set(burn_sizes)):
        _run_burn.lower(state, keys[:c], *args).compile()
    for c in sorted(set(keep_sizes)):
        _run_keep.lower(state, keys[burn_in:burn_in + c], *args).compile()

    # ---- run ------------------------------------------------------------------
    B_keep = np.empty((n_keep, p, H), dtype=np.float32)   # stored on host
    s2_keep = np.empty((n_keep, p), dtype=np.float32)
    hs_keep = np.empty((n_keep,), dtype=np.int32)

    t_start = time.perf_counter()
    report = max(1, n_iter // 10)
    last_report = 0

    # burn-in: advance without collecting (audit the carried state per chunk)
    start = 0
    for c in burn_sizes:
        state = _run_burn(state, keys[start:start + c], *args)
        start += c
        _audit_host((state.B, state.sigma2, state.eta, state.D, state.V), start)
        if verbose and (start - last_report >= report or start == n_iter):
            print(f"GS_CSP: sweep {start}/{n_iter}", flush=True)
            last_report = start

    # kept phase: collect every sweep per chunk, thin on the host
    kept = 0
    for c in keep_sizes:
        state, (Bc, s2c, hsc) = _run_keep(state, keys[start:start + c], *args)
        Bc, s2c = np.asarray(Bc), np.asarray(s2c)
        _audit_host((Bc, s2c, state.eta, state.D, state.V), start + c)
        # global sweep indices (after burn-in) covered by this chunk
        idx = np.arange(start - burn_in, start - burn_in + c)
        sel = (idx + 1) % thin == 0                     # keep-every-thin
        take = idx[sel]
        B_keep[kept:kept + take.size] = Bc[sel]
        s2_keep[kept:kept + take.size] = s2c[sel]
        hs_keep[kept:kept + take.size] = np.asarray(hsc)[sel]
        kept += take.size
        start += c
        if verbose and (start - last_report >= report or start == n_iter):
            print(f"GS_CSP: sweep {start}/{n_iter}", flush=True)
            last_report = start

    runtime = time.perf_counter() - t_start
    if kept != n_keep:
        raise RuntimeError(
            f"kept {kept} draws but expected {n_keep}: the thinning "
            "bookkeeping is inconsistent -- please report this bug"
        )

    return {
        "B": B_keep,
        "sigma2": s2_keep,
        "H_star": hs_keep,
        "eta_last": np.asarray(state.eta),
        "D_last": np.broadcast_to(np.asarray(state.D), (p, H)),
        "V_last": np.asarray(state.V),
        "H_star_last": int(np.count_nonzero(np.asarray(state.Z) > np.arange(H))),
        "seed": seed,
        "initialization_method": initialization_info["method"],
        "initialization_info": initialization_info,
        "runtime_sec": runtime,
    }
