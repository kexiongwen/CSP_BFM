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
* The chain runs in float32. Data-driven starts use host float64 SVD
  on the same prepared float32 input.
* The official and PPCA starts use `init_seed` independently
  of the sweep seed. Spectral-varimax uses `init_seed` for surplus
  columns and a separate child of the Gibbs key for its initial
  conditional draws.
* Nested lax.scan loops execute complete groups of thin sweeps on
  device. Only the final draw of each group is copied to the host.
  Burn-in and any incomplete final group advance without collecting.
  Each distinct chunk shape is compiled before timing the scan loop.
* Device-side checks cover B, sigma2 and the free stick logits on every
  sweep, and the remaining continuous state at chunk boundaries.
  The host checks a single flag per chunk.

Implementation: JAX-based, functional style.
"""

import os
import time
import warnings
from functools import partial
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .B_sample import B_sample
from .eta_sample import eta_sample
from .shrinkage import (
    _draw_stick_logits,
    _slab_variances,
    _stick_fractions,
    make_log_t_constant,
    shrinkage,
)
from .Sigma2_sample import sigma2_sample
from ._ppca import ppca_seeds
from ._spectral import spectral_seeds

__all__ = ["GS_CSP"]

_F32 = jnp.float32
_INITIALIZATIONS = ("official", "spectral_varimax", "ppca")

# Target maximum sweeps between host checks. Keep a thinning group
# intact even when thin exceeds this target.
_CHUNK = 500
# Cap on device-side collected draws per chunk, in bytes.
_CHUNK_BYTES = 256 * 2 ** 20


class _State(NamedTuple):
    B: jax.Array       # (p, H)
    sigma2: jax.Array  # (p,)
    eta: jax.Array     # (H, n)
    D: jax.Array       # (H,) column standard deviations
    stick_logits: jax.Array  # (H-1,) log odds of the free sticks
    Z: jax.Array       # (H,) zero-based allocation labels


def _initial_stick_logits(key, H, alpha):
    """Draw the free Beta(1, alpha) sticks for the spectral start."""
    return _draw_stick_logits(key, 1.0, alpha, H)


def _initialization_key(init_seed):
    if (isinstance(init_seed, (bool, np.bool_))
            or not isinstance(init_seed, Integral) or init_seed < 0):
        raise ValueError(f"init_seed must be a nonnegative integer, got {init_seed!r}")
    # SeedSequence consumes all bits of the seed. A separate namespace keeps
    # this stream independent of the sweep keys even when the seed values match.
    seed_sequence = np.random.SeedSequence(int(init_seed), spawn_key=(0x43535049,))
    seed_words = seed_sequence.generate_state(2)
    return jax.random.fold_in(jax.random.PRNGKey(seed_words[0]), seed_words[1])


def _uniform_stick_logits(H):
    # Uniform label weights require v_l = 1/(H-l+1), odds 1/(H-l).
    return -jnp.log(jnp.arange(H - 1, 0, -1, dtype=_F32))


def _official_initial_state(X, H, init_seed):
    """Authors' R starting values at the caller's fixed truncation."""
    n, p = X.shape
    k_B, k_eta = jax.random.split(_initialization_key(init_seed))
    state = _State(
        B=jax.random.normal(k_B, (p, H), dtype=_F32),
        sigma2=jnp.ones((p,), dtype=_F32),
        eta=jax.random.normal(k_eta, (H, n), dtype=_F32),
        D=jnp.ones((H,), dtype=_F32),
        stick_logits=_uniform_stick_logits(H),
        Z=jnp.full((H,), H - 1, dtype=jnp.int32),
    )
    info = {"method": "official", "seed": int(init_seed), "initial_active_factors": H - 1}
    return state, info


def _ppca_initial_state(X, H, init_seed, ppca_q, a_theta, b_theta, theta_inf):
    """Carry PPCA into the first loading draw through eta, D and sigma2."""
    k_theta, k_eta = jax.random.split(_initialization_key(init_seed))
    B0, sigma2_0, info = ppca_seeds(X, H, ppca_q=ppca_q)
    B, sigma2 = jnp.asarray(B0), jnp.asarray(sigma2_0)
    q = info["ppca_q"]
    # All zero-based labels equal q, so exactly columns 0..q-1 are slab.
    # Calling shrinkage here would resample those labels and the stick.
    Z = jnp.full((H,), q, dtype=jnp.int32)
    slab = _slab_variances(k_theta, B[:, :q], a_theta, b_theta)
    theta = jnp.concatenate([slab, jnp.full((H - q,), theta_inf, dtype=_F32)])
    D = jnp.sqrt(theta).astype(_F32)
    eta = eta_sample(k_eta, X, B, sigma2)
    scales = np.asarray(D)
    if not (np.isfinite(eta).all() and np.isfinite(scales).all() and (scales > 0).all()):
        raise ValueError(
            "PPCA requires finite initial scores and positive finite column "
            "scales in float32; check the data scale and hyperparameters"
        )
    info.update(seed=int(init_seed), initial_active_factors=q)
    return _State(B, sigma2, eta, D, _uniform_stick_logits(H), Z), info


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
    D, stick_logits, Z = shrinkage(
        k_sh, B, state.stick_logits, alpha, a_theta, b_theta, theta_inf,
        constant, logit_sticks=True,
    )
    return _State(B, sigma2, eta, D[0], stick_logits, Z)


@partial(jax.jit, static_argnames=("thin",))
def _run_chunk(state, keys, *args, thin):
    """Advance every key in order. A None stride disables collection."""
    def advance(carry, key):
        current, valid = carry
        current = _sweep(current, key, *args)
        valid = (valid & jnp.isfinite(current.B).all()
                 & jnp.isfinite(current.sigma2).all()
                 & jnp.isfinite(current.stick_logits).all())
        return (current, valid), None

    def collect(carry, group):
        carry, _ = jax.lax.scan(advance, carry, group)
        last, _ = carry
        h_star = (last.Z > jnp.arange(last.Z.size)).sum(dtype=jnp.int32)
        return carry, (last.B, last.sigma2, h_star)

    if thin is None:
        (state, valid), draws = jax.lax.scan(advance, (state, True), keys)
    else:
        groups = keys.reshape((-1, thin, *keys.shape[1:]))
        (state, valid), draws = jax.lax.scan(collect, (state, True), groups)

    valid = valid & jnp.isfinite(state.eta).all() & jnp.isfinite(state.D).all()
    return state, valid, draws


def _chunk_plan(n_iter, burn_in, thin, p, H):
    """Yield half-open key ranges and the collection stride for each chunk."""
    # The memory budget applies to emitted draws, not to all sweeps.
    draw_bytes = 4 * (p * H + p + 1)
    groups = max(1, min(_CHUNK // thin, _CHUNK_BYTES // draw_bytes))
    keep_end = n_iter - (n_iter - burn_in) % thin
    for begin, end, size, stride in (
        (0, burn_in, _CHUNK, None),
        (burn_in, keep_end, groups * thin, thin),
        (keep_end, n_iter, _CHUNK, None),
    ):
        for start in range(begin, end, size):
            yield start, min(start + size, end), stride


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
    ppca_q: int | None = None,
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
        The prior expected number of active factors before truncation.
        The log-Gamma sampler requires a positive normal float32 shape.
    a_theta, b_theta : float
        IG(a_theta, b_theta) slab of the spike-and-slab prior on
        theta_h.  a_theta > 1 is required by the paper's Theorem 2
        (finite E(theta_h), full prior support for Omega). Positive values
        at or below 1 issue a RuntimeWarning. Paper default a_theta = b_theta = 2.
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
        Controls the official start and PPCA's conditional variance and
        score draws independently of the Gibbs seed. In spectral-varimax
        mode, controls only surplus loading columns.
    initialization : {"official", "spectral_varimax", "ppca"}, default "official"
        Selects the state before the first Gibbs sweep.
    ppca_q : int or None, default None
        Initial active count for "ppca". Defaults to min(H - 1, r - 1),
        where r is the numerical rank of the prepared data. Requires r >= 2
        and 1 <= ppca_q <= min(H - 1, r - 1). Must be None for other starts.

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
        "V_last"  : (H,) final stick fractions (placeholder 0 last).
                    Float32 fractions may round to 0 or 1;
        "stick_logits_last" : (H-1,) final free stick log odds as carried
                    between sweeps, without probability clipping;
        "H_star_last" : int, active factors at the final state;
        "seed"    : the seed actually used;
        "initialization_method" : selected initialization method;
        "initialization_info" : method and initialization seed, plus
                    start-specific diagnostics. PPCA reports ppca_q,
                    ppca_q_auto, numerical_rank, rank_tolerance, tail_columns,
                    noise_variance and initial_active_factors;
        "initialization_sec" : seconds to prepare sweep keys and the initial state;
        "compile_sec" : seconds to prepare the distinct scan executables;
        "sampling_sec" : synchronized execution time of all scan chunks, including
                    burn-in and trailing sweeps, excluding host transfers;
        "runtime_sec" : wall-clock seconds of the whole scan loop, including host
                    transfers and checks, excluding initialization and compilation.

    The official start draws independent standard normal loadings and scores,
    sets noise and column variances to one, gives all H labels equal weight,
    and assigns every column the last label. Its initial active count is H-1.
    Initialization is excluded from the sweep count.

    The spectral alternative initializes B by SVD and varimax and uses
    the residual second moments with a five-percent floor for sigma_j^2.
    It samples initial scores and shrinkage parameters conditional on these
    loadings, so the first loading update uses the spectral starting point.

    PPCA uses principal loadings without rotation and a common residual
    variance, which must be finite in float32 and at least sqrt(tiny).
    The first q columns start in the slab, with conditional inverse-gamma
    variances. The other loadings start at zero with spike variance.
    Uniform weights and conditional scores complete the start. The first
    sweep updates all H columns and each variable's noise variance.

    Every sweep checks B, sigma2 and stick logits on device. Each chunk also
    checks the final eta and D. A failed check raises FloatingPointError.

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
    # Subnormal shapes can flush to zero in the log-Gamma boost for
    # unoccupied tail sticks. Reject them before entering the compiled scan.
    f32 = np.finfo(np.float32)
    if not float(f32.tiny) <= float(alpha) <= float(f32.max):
        raise ValueError("alpha must be in the positive normal float32 range")
    alpha = np.float32(alpha)
    if not isinstance(initialization, str) or initialization not in _INITIALIZATIONS:
        raise ValueError(
            f"initialization must be one of {_INITIALIZATIONS}, got {initialization!r}"
        )
    if ppca_q is not None and initialization != "ppca":
        raise ValueError('ppca_q requires initialization="ppca"')
    if a_theta <= 1.0:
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

    t_init = time.perf_counter()
    # Reserve a child for the spectral start outside the sweep stream.
    keys_all = jax.random.split(key, n_iter + 1)
    keys, key_init = keys_all[:n_iter], keys_all[n_iter]

    # ---- initialize ---------------------------------------------------------
    if initialization == "official":
        state, initialization_info = _official_initial_state(X, H, init_seed)
    elif initialization == "ppca":
        state, initialization_info = _ppca_initial_state(
            X, H, init_seed, ppca_q, a_theta, b_theta, theta_inf,
        )
    else:
        B_seed, sigma2_seed, initialization_info = spectral_seeds(X, H, seed=init_seed)
        B = jnp.asarray(B_seed, dtype=_F32)
        sigma2 = jnp.asarray(sigma2_seed, dtype=_F32)
        k_v, k_eta, k_sh = jax.random.split(key_init, 3)
        eta = eta_sample(k_eta, X, B, sigma2)
        prior_logits = _initial_stick_logits(k_v, H, alpha)
        if not bool(jnp.isfinite(prior_logits).all()):
            raise FloatingPointError("non-finite initial stick logits, check alpha")
        D, stick_logits, Z = shrinkage(
            k_sh, B, prior_logits,
            alpha, a_theta, b_theta, theta_inf, constant, logit_sticks=True,
        )
        if not bool(jnp.isfinite(stick_logits).all()):
            raise FloatingPointError("non-finite spectral stick logits, check alpha")
        state = _State(B, sigma2, eta, D[0], stick_logits, Z)

    jax.block_until_ready((state, keys))
    initialization_sec = time.perf_counter() - t_init

    n_keep = (n_iter - burn_in) // thin
    args = (X, alpha, a_theta, b_theta, theta_inf, constant, a_sigma, b_sigma)

    # ---- ahead-of-time compilation ------------------------------------------
    plan = list(_chunk_plan(n_iter, burn_in, thin, p, H))
    # The stride and chunk length determine the scan shapes. Burn-in and
    # trailing sweeps use the same no-output runner for a given length.
    t_compile = time.perf_counter()
    runners = {}
    for length, stride in dict.fromkeys((end - start, s) for start, end, s in plan):
        if jax.config.jax_disable_jit:
            # AOT executables cannot run under jax.disable_jit().
            runners[length, stride] = partial(_run_chunk, thin=stride)
        else:
            runners[length, stride] = _run_chunk.lower(
                state, keys[:length], *args, thin=stride,
            ).compile()
    compile_sec = time.perf_counter() - t_compile

    # ---- run ------------------------------------------------------------------
    B_keep = np.empty((n_keep, p, H), dtype=np.float32)   # stored on host
    s2_keep = np.empty((n_keep, p), dtype=np.float32)
    hs_keep = np.empty((n_keep,), dtype=np.int32)

    t_start = time.perf_counter()
    report = max(1, n_iter // 10)
    last_report = 0

    kept = 0
    sampling_sec = 0.0
    for start, end, stride in plan:
        run = runners[end - start, stride]
        chunk_keys = jax.block_until_ready(keys[start:end])
        t_chunk = time.perf_counter()
        state, valid, draws = jax.block_until_ready(run(state, chunk_keys, *args))
        sampling_sec += time.perf_counter() - t_chunk
        valid, draws = jax.device_get((valid, draws))
        if not valid:
            raise FloatingPointError(
                f"non-finite sampler state detected in the chunk ending "
                f"at sweep {end}. Discard this chain and check the data "
                "scale and hyperparameters."
            )
        if draws is not None:
            Bc, s2c, hsc = draws
            stop = kept + len(hsc)
            B_keep[kept:stop] = Bc
            s2_keep[kept:stop] = s2c
            hs_keep[kept:stop] = hsc
            kept = stop
        if verbose and (end - last_report >= report or end == n_iter):
            print(f"GS_CSP: sweep {end}/{n_iter}", flush=True)
            last_report = end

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
        "V_last": np.asarray(_stick_fractions(state.stick_logits)),
        "stick_logits_last": np.asarray(state.stick_logits),
        "H_star_last": int(np.count_nonzero(np.asarray(state.Z) > np.arange(H))),
        "seed": seed,
        "initialization_method": initialization_info["method"],
        "initialization_info": initialization_info,
        "initialization_sec": initialization_sec,
        "compile_sec": compile_sec,
        "sampling_sec": sampling_sec,
        "runtime_sec": runtime,
    }
