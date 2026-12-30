"""Native CUSP initializations and sampler from Section 6.1."""

NAME = "cusp"
PACKAGE = "CSP_JAX"
STARTS = {"ppca": "ppca", "standard_normal": "official"}
PPCA_RULE = "min(H - 1, rank - 1)"
PPCA_INIT_SEED = 2026
MODEL = dict(H=50, alpha=5., a_theta=2., b_theta=2., theta_inf=.002,
             a_sigma=1., b_sigma=.3, ppca_q=None)
WIDTH = MODEL["H"]
CPU_DEFAULT = False


def sample(X, start, seeds, model):
    """The official start draws independent standard normal loadings and scores."""
    import jax
    import CSP_JAX

    method = STARTS[start]
    init_seed = PPCA_INIT_SEED if start == "ppca" else seeds["init_seed"]
    with jax.enable_x64(False):
        out = CSP_JAX.GS_CSP(X, **model, initialization=method, seed=seeds[start],
                             init_seed=init_seed, verbose=False)
    info = out["initialization_info"]
    if (out["seed"] != seeds[start] or out["initialization_method"] != method
            or info["method"] != method or info["seed"] != init_seed):
        raise ValueError("Unexpected CUSP initialization or seed")
    if start == "ppca":
        q = min(model["H"] - 1, info["numerical_rank"] - 1)
        if not info["ppca_q_auto"] or info["ppca_q"] != q:
            raise ValueError("Expected the native CUSP PPCA dimension")
    return out["B"], out["sigma2"], out["sampling_sec"]
