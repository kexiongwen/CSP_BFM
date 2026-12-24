"""Independent checks of the CSP label probabilities and column scales."""

import math

import jax
import numpy as np
import pytest

from CSP_JAX import make_log_t_constant, shrinkage, z_logits


def _fraction_weights(V):
    eps = np.finfo(np.float32).eps
    v = V[:-1].astype(np.float64)
    v[v == 0] = eps
    v[v == 1] = 1 - eps
    return np.r_[v, 1.] * np.cumprod(np.r_[1., 1. - v])


def _reference_probabilities(B, V, a, b, spike):
    """Integrate the inverse-gamma slab in float64 and multiply by stick masses."""
    p, H = B.shape
    omega = _fraction_weights(V)
    probs = np.empty((H, H))
    for h, column in enumerate(B.astype(np.float64).T):
        half_energy = 0.5 * (column @ column)
        # Both densities omit the common (2 pi)^(-p/2) factor.
        log_spike = -p / 2 * math.log(spike) - half_energy / spike
        log_slab = (math.lgamma(a + p / 2) - math.lgamma(a) + a * math.log(b)
                    - (a + p / 2) * math.log(b + half_energy))
        log_density = np.full(H, log_spike)
        log_density[h + 1:] = log_slab
        weights = omega * np.exp(log_density - log_density.max())
        probs[h] = weights / weights.sum()
    return probs


@pytest.mark.parametrize("p, scales, stick", [
    (3, [0.4, 0.3], [0.75, 0.]),
    (8, [0.1, 0.5, 0.3, 0.8, 0.4], [0.35, 0.2, 0.7, 0.9, 0.]),
    # Large common offsets within the slab can erase differences in log omega.
    # For the last column, even the spike log density would overflow float32.
    (4096, [1e5, 1e3, 0.2, 0., 1e17], [0.1, 0.45, 0.6, 0.8, 0.]),
    (5, [0., 0.5, 1.], [0., 1., 0.9]),
    (5, [0., 0.5, 1.], [1e-15, 1. - 2.**-24, 0.]),
])
def test_centered_logits_match_marginal_probabilities(p, scales, stick):
    a, b, spike = 2.5, 1.7, 0.05
    B = np.tile(np.asarray(scales, np.float32), (p, 1))
    V = np.asarray(stick, np.float32)
    logits = np.asarray(jax.jit(z_logits)(
        B, V, a, b, spike, make_log_t_constant(p, a, b)
    ))
    assert np.isfinite(logits).all()
    np.testing.assert_allclose(logits[-1], np.log(_fraction_weights(V)), rtol=2e-6)
    logits = logits.astype(np.float64)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probs, _reference_probabilities(B, V, a, b, spike),
                               rtol=5e-6, atol=2e-7)


def test_shrinkage_draws_use_same_loading_energies_and_full_label_counts():
    p, H = 8, 5
    a, b, spike, alpha = 2.5, 1.7, 0.05, 3.
    B = np.random.default_rng(7).normal(size=(p, H)).astype(np.float32)
    B[:, 1::2] *= 0.1
    V = np.array([0.35, 0.2, 0.7, 0.9, 0.], np.float32)
    key = jax.random.PRNGKey(42)
    D, V_new, Z = map(np.asarray, shrinkage(
        key, B, V, alpha, a, b, spike, make_log_t_constant(p, a, b)
    ))

    k_z, k_v, k_t = jax.random.split(key, 3)
    probs = _reference_probabilities(B, V, a, b, spike)
    expected = jax.random.categorical(k_z, np.log(probs).astype(np.float32), axis=1)
    np.testing.assert_array_equal(Z, expected)
    counts = np.bincount(Z, minlength=H).astype(np.float32)
    greater = np.array([np.count_nonzero(Z > l) for l in range(H - 1)], np.float32)
    v = jax.random.beta(k_v, 1. + counts[:-1], alpha + greater, dtype=np.float32)
    np.testing.assert_allclose(V_new, np.r_[v, 0.], rtol=1e-6)

    active = Z > np.arange(H)
    assert active.any() and not active[-1]
    g = np.asarray(jax.random.gamma(k_t, a + p / 2, (H,), dtype=np.float32))
    rates = b + 0.5 * np.sum(B.astype(np.float64)**2, axis=0)
    theta = np.where(active, rates / g, spike)
    np.testing.assert_allclose(D**2, np.broadcast_to(theta, B.shape), rtol=1e-6)


def test_logit_and_fraction_blocks_agree_for_interior_sticks():
    B = np.random.default_rng(3).normal(size=(7, 5)).astype(np.float32)
    V = np.array([0.35, 0.2, 0.7, 0.9, 0.], np.float32)
    u = np.log(V[:-1]) - np.log1p(-V[:-1])
    args = (2.5, 1.7, 0.05, make_log_t_constant(7, 2.5, 1.7))
    scores = z_logits(B, u, *args, logit_sticks=True)
    np.testing.assert_allclose(jax.nn.softmax(scores, axis=1),
                               _reference_probabilities(B, V, *args[:3]),
                               rtol=5e-6, atol=2e-7)
    key = jax.random.PRNGKey(11)
    D, v_new, Z = shrinkage(key, B, V, 3., *args)
    D_log, u_new, Z_log = shrinkage(key, B, u, 3., *args, logit_sticks=True)
    np.testing.assert_array_equal(Z_log, Z)
    np.testing.assert_array_equal(D_log, D)
    assert u_new.shape == (4,) and v_new.shape == (5,) and v_new[-1] == 0
    np.testing.assert_allclose(v_new[:-1], 1 / (1 + np.exp(-np.asarray(u_new, np.float64))),
                               rtol=2e-6)
    with pytest.raises(ValueError, match="V.shape"):
        z_logits(B, V, *args, logit_sticks=True)
    with pytest.raises(ValueError, match="V.shape"):
        shrinkage(key, B, u, 3., *args)


def test_extreme_stick_logits_preserve_both_tails_and_terminal_remainder():
    u = np.array([-100., 100., 0., -30.], np.float32)
    B = np.zeros((3, len(u) + 1), np.float32)
    logits = jax.jit(z_logits, static_argnames="logit_sticks")(
        B, u, 2., 2., 0.05, make_log_t_constant(3, 2., 2.), logit_sticks=True,
    )
    # Only the second stick takes nearly all remaining mass. The third
    # divides its tiny residual in half. No fraction can recover both tails.
    expected = [-100., 0., -100. - math.log(2), -130. - math.log(2), -100. - math.log(2)]
    assert np.isfinite(logits).all()
    np.testing.assert_allclose(logits[-1], expected, atol=1e-5)


def test_nearly_exhausted_stick_can_still_give_both_branches_mass():
    # sigmoid(30) rounds to 1 in float32. The first column's large
    # likelihood ratio offsets the small remaining mass of the stick.
    B = np.array([[1.8, 0., 0.]], np.float32)
    u = np.array([30., math.log(3)], np.float32)
    logits = z_logits(B, u, 2., 2., 0.05, make_log_t_constant(1, 2., 2.),
                      logit_sticks=True)

    # Compute the odds in float64 using R_1/v_1 = exp(-u_1).
    x = float(B[0, 0])
    spike = math.exp(-x*x / 0.1) / math.sqrt(0.05)
    slab = math.gamma(2.5) * 2.**2 / (2. + x*x / 2.)**2.5
    odds = math.exp(-30.) * slab / spike
    expected = np.array([1., 0.75 * odds, 0.25 * odds]) / (1. + odds)
    np.testing.assert_allclose(jax.nn.softmax(logits[0]), expected, rtol=4e-6)


def test_conditional_tail_weights_survive_a_large_common_offset():
    # In float32, adding either log(.75) or log(.25) to -2**27 erases
    # the difference. In the first row the slab dominates the spike.
    B = np.array([[1e4, 0., 0.]], np.float32)
    u = np.array([2.**27, math.log(3)], np.float32)
    logits = jax.jit(z_logits, static_argnames="logit_sticks")(
        B, u, 2., 2., 0.05, make_log_t_constant(1, 2., 2.), logit_sticks=True,
    )
    np.testing.assert_allclose(jax.nn.softmax(logits[0]), [0., 0.75, 0.25], atol=1e-6)
