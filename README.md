<h1 align="center">CSP_JAX</h1>

<p align="center">
  Bayesian factor analysis with a <b>cumulative shrinkage process</b> prior, in JAX.<br/>
  <sub>JAX implementation of the Gibbs sampler from Legramanti, Durante &amp; Dunson (2020), <i>Biometrika</i> 107(3), 745–752.</sub>
</p>

<p align="center">
  <a href="https://doi.org/10.1093/biomet/asaa008"><img alt="Paper: Biometrika 2020" src="https://img.shields.io/badge/paper-Biometrika%202020-blue"></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
  <img alt="JAX 0.4.36+" src="https://img.shields.io/badge/JAX-%E2%89%A50.4.36-orange">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
</p>

CSP_JAX fits the Gaussian factor model with an **increasing-shrinkage prior** on
the factor variances. Redundant factors are progressively pushed to zero by a
stick-breaking spike-and-slab prior, so the number of factors is learned from
the data rather than fixed in advance — the paper's headline feature. The package
provides exact Gibbs sampling, a small sklearn-style estimator, and optional
Rotation-Sign-Permutation (RSP) post-processing for factor switching.

## Highlights

- **Automatic dimension selection** — `H* = Σ_h 1(z_h > h)` is sampled every
  sweep and summarized by `n_factors()` / `h_star_summary()`.
- **Exact Gibbs sampler** — every block is an exact full conditional (whitened
  perturb-and-solve for the factors and loadings, conjugate updates elsewhere);
  no Metropolis–Hastings tuning.
- **Reproducibility** — the same initialization method, `seed` and
  `init_seed` reproduce the chain on the same backend.
- **sklearn-style estimator** — fitted accessors, credible-interval dimension
  rule, RSP alignment, on-demand factor scores, Monte Carlo moments of `Σ`.
- **Optional diagnostics** — per-entry ESS via ArviZ.

## Installation

```bash
pip install -e .            # core: jax>=0.4.36, numpy
pip install -e ".[ess]"     # + arviz      (ESS diagnostics)
pip install -e ".[rsp]"     # + optax      (RSP alignment when H > 7)
```

Python ≥ 3.12. No build step is required; the package also works directly from
the repository root.

## Quick start

### Functional interface

```python
import numpy as np
from CSP_JAX import GS_CSP

rng = np.random.default_rng(0)
B_true = np.zeros((60, 3))
B_true[:20, 0] = 1.0
B_true[20:40, 1] = 1.5
B_true[40:, 2] = 0.8
X = rng.standard_normal((400, 3)) @ B_true.T + 0.5**0.5 * rng.standard_normal((400, 60))
X -= X.mean(axis=0)                       # the model has zero mean

out = GS_CSP(X, H=10, n_iter=1500, burn_in=500, seed=2025, verbose=False)
print(out["H_star"].mean())               # posterior mean active-factor count
```

The driver returns `"B" (S, p, H)`, `"sigma2" (S, p)` and `"H_star" (S,)`,
plus the last completed sweep's scores, loading prior standard deviations,
sticks and active count (`"eta_last"`, `"D_last"`, `"V_last"`, `"H_star_last"`).
These describe sweep `n_iter` even when thinning skips that sweep.
`"seed"`, `"runtime_sec"`, `"initialization_method"` and
`"initialization_info"` describe the run and its starting state.

### Estimator interface

```python
from CSP_JAX import GibbsCSP

gs = GibbsCSP(H=10, seed=2025).fit(X)
# Defaults: alpha=5, b_sigma=0.3, n_iter=20000, burn_in=10000
# thin=10, center=False  -> 1000 kept draws
gs.n_factors()                 # posterior median of H*  (the CSP rule)
gs.h_star_summary()            # mean / median / 95% credible interval of H*
gs.B_hat_, gs.Sigma_           # posterior-mean loadings, plug-in covariance
gs.Sigma_mc_, gs.Sigma_var_    # Monte Carlo posterior moments of Sigma
```

The estimator defaults to `center=False`; pass `center=True` when the input
columns have not already been centered.

## Initialization

Both `GS_CSP` and `GibbsCSP` default to `initialization="official"`.
Other options are `"prior"`, `"prior_mean_variance"`, `"prior_mean_precision"` and
`"spectral_varimax"`. All five use the caller's fixed truncation `H` and accept data of shape
`(n, p)` with `n >= 2`, `p >= 1` and finite float32 values.

### Official start

The initial loadings and factor scores are independent standard normal
draws. All noise and column variances start at one, including the terminal
column. The initial label weights are uniform. Every label starts at
`H` in the authors' one-based indexing, giving an initial active count
of `H - 1`. The first loading update uses the initial scores and variances.
The first posterior count comes from labels sampled later in that sweep.
[Authors' R initialization](https://github.com/siriolegramanti/CUSP/blob/593806f4c91871512c19d1894beaa7ae2fd08fe0/cusp.R#L38-L46)

Every mode uses the same sweep order as the authors. Draw the loadings,
update the noise variances, draw the factor scores, then update the labels,
stick weights and column variances. Each stored `H_star` counts labels
sampled using the loadings from that same sweep. `n_iter` counts complete
sweeps beginning with the first loading update.
[Authors' Gibbs updates](https://github.com/siriolegramanti/CUSP/blob/593806f4c91871512c19d1894beaa7ae2fd08fe0/cusp.R#L55-L110)

### Prior start

1. Draw each observation's factor scores independently from the standard
   multivariate normal.
2. Draw the beta sticks, then sample each column's label from the resulting
   stick weights. Spike columns get variance `theta_inf` and slab columns
   draw their variance from `IG(a_theta, b_theta)`. The last column is a spike.
3. Draw each variable's noise variance independently from `IG(a_sigma, b_sigma)`.
   The first sweep uses these scores, column variances and noise variances
   in the Gaussian loading update.

`init_seed` (default `2026`) controls the entire prior start independently
of the Gibbs `seed`. This start accepts constant columns.
After fitting, `gs.initialization_method_` records the
method and `gs.initialization_info_["initial_active_factors"]` counts the
starting slab columns. Use `gs.H_star_samples_` for counts from retained
posterior draws.

### Prior mean variance start

Use `initialization="prior_mean_variance"` to initialize column variances
and stick fractions at their prior means. The slab mean is finite only for
`a_theta > 1`. For one-based column indices, the marginal slab probability is

$$
q_h = \Pr(z_h > h) =
\begin{cases}
(\alpha/(1+\alpha))^h & h < H,\\
0 & h = H.
\end{cases}
$$

The first loading update uses the square root of the marginal mean variance

$$
\theta_h^{(0)} = E[\theta_h]
= (1-q_h)\theta_\infty + q_h\frac{b_\theta}{a_\theta-1},
\qquad D_h^{(0)} = \sqrt{\theta_h^{(0)}}.
$$

The initial stick fractions are $v_l^{(0)}=1/(1+\alpha)$ for $l<H$.
The last label receives all remaining mass, so the last column variance
is exactly $\theta_\infty$. With the same `init_seed`, the scores and
noise variances match the `"prior"` start. The first sweep samples labels
from the new loadings and these initial stick weights, then draws fresh
sticks and column variances. As for the mean precision start below,
`initial_column_std` records the initial scales. There is no
`initial_active_factors` count before the first label draw.

```python
gs = GibbsCSP(H=10, initialization="prior_mean_variance", seed=2025).fit(X)
print(gs.initialization_info_["initial_column_std"])
```

### Prior mean precision start

Use `initialization="prior_mean_precision"` to initialize each column's
precision at its prior mean. With the same `init_seed`, the scores, sticks
and noise variances match the `"prior"` start. Using the same marginal
slab probabilities $q_h$ defined above, the initial scales satisfy

$$
\theta_h^{(0)} = \frac{1}{E[\theta_h^{-1}]}
= \left(\frac{1-q_h}{\theta_\infty}+q_h\frac{a_\theta}{b_\theta}\right)^{-1},
\qquad D_h^{(0)} = \sqrt{\theta_h^{(0)}}.
$$

This fixes the last variance at $\theta_\infty$. The first sweep samples
labels using the new loadings and the initial random sticks, then updates
sticks and column variances as usual.

```python
gs = GibbsCSP(H=10, initialization="prior_mean_precision", seed=2025).fit(X)
print(gs.initialization_info_["initial_column_std"])
```

### Spectral-varimax start

For the previous data-dependent start, pass
`initialization="spectral_varimax"`. It uses the prepared float32 data
and the following procedure, adapted from [LH_BFM](https://github.com/kexiongwen/LH_BFM).

1. A host-side float64 thin SVD retains `r = min(H, numerical_rank(X))`
   directions, using the float32 rank tolerance
   `max(n, p) * eps_float32 * d_max`. Their loadings are
   `Q_r D_r / sqrt(n)`, followed by orthogonal varimax.
2. Each variable's initial noise variance is its unexplained second moment,
   floored at 5% of its observed second moment. These starting variances
   are computed before rotation.
3. If `H > r`, only the extra columns receive normal perturbations from a
   local NumPy generator controlled by `init_seed=2026`. Their entry variance
   is `noise_j * min(1/n, 0.01/(H-r))`.
4. All columns are stably ordered by decreasing
   `sum_j (B_jk**2 + noise_j/n)**0.25`, matching the increasing-shrinkage
   coordinate order. Given these loadings and noise variances, draw initial
   conditional scores. Use the same loadings and initial stick to draw the
   shrinkage variables. The resulting scores and column scales carry the
   spectral information into the first loading update.

When `H <= r`, `init_seed` has no effect on the spectral loading seeds.
The spectral procedure requires nonconstant
columns, a resolved singular direction, and representable float32 starting
scales. Its `initialization_info_` records rank, tail size, column
permutation and varimax diagnostics.

## Model

For observations $x_i \in \mathbb{R}^p$ and latent factors $\eta_i \in \mathbb{R}^H$,

$$
x_i = \Lambda\eta_i + \varepsilon_i,\qquad
\eta_i \sim \mathcal{N}_H(0, I_H),\qquad
\varepsilon_i \sim \mathcal{N}_p(0,\Omega),\qquad
\Omega = \operatorname{diag}(\sigma_1^2,\dots,\sigma_p^2),
$$

with the cumulative shrinkage process prior (paper eq. 6) on the column
variances of $\Lambda=(\lambda_{jh})$:

$$
(\theta_h \mid \pi_h) \sim (1-\pi_h)\operatorname{IG}(a_\theta,b_\theta) +
  \pi_h\,\delta_{\theta_\infty},
\qquad
\pi_h=\sum_{l\le h}\omega_l,
\qquad
\omega_l=v_l\prod_{m<l}(1-v_m),
\qquad
v_h \sim \operatorname{Be}(1,\alpha),
$$

truncated at $H$ columns ($v_H=1$), with
$(\lambda_{jh}\mid\theta_h)\sim\mathcal{N}(0,\theta_h)$ and
$\sigma_j^2\sim\operatorname{IG}(a_\sigma,b_\sigma)$.
Because $\pi_h$ increases with $h$, later factors are shrunk harder; the
truncation leaves at most $H-1$ active factors and `H*` counts them.
$\alpha$ equals the prior expected number of active factors in the infinite
process, before truncation. Current implementation defaults are
$\alpha=5$, $a_\theta=b_\theta=2$, $\theta_\infty=0.05$, and
$(a_\sigma,b_\sigma)=(1,0.3)$, matching the paper's simulation settings.

> [!NOTE]
> - `a_theta > 1` is required for the paper's Theorem 2 and for the
>   `"prior_mean_variance"` start. For `0 < a_theta <= 1`, that start raises
>   `ValueError`. Other starts issue a `RuntimeWarning` and can still run.
> - `H = p + 1` is the conservative truncation; larger `H` issues a
>   `RuntimeWarning` (paper §3.3). Monitor `E(π_H) = 1 - (α/(1+α))^H` to check
>   that `H` is large enough.
> - Algorithm 2 (adaptive `H`) is not ported.

## Factor switching (RSP)

Raw MCMC draws can differ by orthogonal transforms (rotation, sign, permutation),
so their elementwise mean may obscure the loading structure. `align_factors()`
post-processes the retained draws with `CSP_JAX._rsp` — a per-draw varimax
rotation followed by exact sign-permutation alignment (Papastamoulis &
Ntzoufras 2022; Rey-Sáez & Revuelta 2026):

```python
gs.align_factors()             # varimax + signed-permutation alignment
gs.B_aligned_                  # (S, p, H) aligned draws; B_samples_ stays raw
gs.rsp_result_                 # losses, signs, permutations, transforms, diagnostics
scores = gs.sample_factors(X, return_eta=True, return_eta_aligned=True, seed=123)
```

> [!IMPORTANT]
> - `B_hat_` becomes the aligned posterior mean; `B_samples_` and `ess()` keep
>   using the raw draws.
> - `H_star_samples_` is unchanged and only meaningful **before** alignment: the
>   varimax rotation mixes spike columns into active ones.
> - `Sigma_` (plug-in) changes under alignment; `Sigma_mc_` (per-draw invariant)
>   does not.
> - RSP `status_code 4` raises `FloatingPointError` with no estimator state
>   change; `status_code 3` warns and accepts the finite results.
> - The varimax tolerance (`eps=1e-5`) monitors relative stagnation of the
>   gradient's nuclear norm. The default `init="auto"` uses representative-draw
>   initialization to mitigate mean cancellation. Neither the stopping tolerance
>   nor this initialization guarantees a global optimum or bounds loading errors.

## Numerical design

- float32 end-to-end. All sampled systems are `I + PSD` by construction and
  solved by plain Cholesky; the factor/loading blocks use whitened
  perturb-and-solve.
- The `z` step works in log space (no exponentiation); `log ω` is assembled from
  an exclusive cumsum of clamped sticks; the Student-t normalizer is computed
  host-side in float64.
- Gibbs keys are split per sweep. The chain runs in chunks using
  `lax.scan` with ahead-of-time compilation. Each chunk is checked for
  finite values on the host.
- `fit()` is transactional (a failure restores the previous estimator state);
  a failed RSP run leaves estimates untouched.

## Package layout

```
CSP_JAX/
├── GS_CSP.py            # sampler driver
├── _spectral.py         # spectral-varimax loading and noise initialization
├── eta_sample.py B_sample.py Sigma2_sample.py shrinkage.py   # Gibbs blocks
├── base.py gibbs.py     # BaseCSP / GibbsCSP estimator
├── ESS.py _posterior.py _factor_scores.py
└── _rsp/                # RSP alignment (varimax + exact sign-permutation)
PBMC/                    # PBMC3k preprocessing and CSP analysis workflow
demos/                   # two executed notebooks
```

## Demos

Both demos use five generating factors, a fixed `H=50`, the official
initialization, `init_seed=2026` and Gibbs `seed=2025`. Both runs used the loadings-first
Gibbs order and retained 1,000 draws from 20,000 sweeps after discarding
the first 10,000 and keeping every tenth subsequent draw.

| Demo | Data | Posterior mean of $H^*$ | 95% credible interval | Relative Frobenius error of the posterior mean covariance |
| --- | --- | ---: | --- | ---: |
| [Demo 1](demos/demo1.ipynb) | Overlapping blocks, $n=100$, $p=1956$ | 4.01 | [4, 4] | 0.422957 |
| [Demo 2](demos/demo2.ipynb) | Sparse loadings and heteroscedastic noise, $n=100$, $p=1000$ | 5.00 | [5, 5] | 0.284626 |

The two CSV tables summarize bulk ESS across upper-triangular covariance
entries, including the diagonal. Each entry uses its own chain of 1,000
covariance draws. Group membership uses the exact generating covariance.
[True zero entries](demos/official_covariance_ess_true_zero.csv) ·
[True nonzero entries](demos/official_covariance_ess_true_nonzero.csv)

## PBMC3k analysis

The PBMC workflow fits `GibbsCSP(center=False)` to `X_scaled`, applies RSP,
weights all 50 conditional-mean score columns by their loading-column L2
norms, and runs Leiden at resolution 0.40. The saved spectral-varimax
analysis produced eight clusters, displayed as 1–8 in its plots. Raw labels
and marker files use zero-based numbering. The native `H*` posterior is
summarized in the original CSP coordinates. [PBMC workflow and saved diagnostics](PBMC/plan.md)

`PBMC/data_processing.py` reproduces the Seurat/Scanpy preprocessing, including
`seurat_v3` HVG selection on counts with `n_top_genes=2000`,
`min_mean=0.0125`, `max_mean=3`, and `min_disp=0.5`, followed by regression of
`total_counts` and `pct_counts_mt` and `scale(max_value=10)`. Only the 2000
HVGs are densified for the `2638 x 2000` model input. The full AnnData retains
`lognorm` for Wilcoxon marker analysis.

`PBMC/PCA.py` builds the independent PCA reference from the same `X_scaled`:
50 components, the first 40 for the neighbor graph, and Leiden resolution 0.7.
PCA is a reference, not cell-type truth. ARI and AMI measure clustering
agreement only; the output field named `nmi` contains AMI for compatibility.

The fixed CSP settings are `H=50`, `alpha=5`, `a_theta=b_theta=2`,
`theta_inf=0.05`, `a_sigma=1`, `b_sigma=0.3`, `n_iter=20000`, `burn_in=10000`,
`thin=10`, `seed=2026` and `init_seed=2026`. The PBMC script inherits
the estimator default, so a new run uses official initialization. RSP is required.
Conditional means are accumulated in batches using each draw's RSP transform
and multiplied by the aligned
`B_hat_` column norms. All 50 weighted columns are used for the Euclidean
neighbor graph and Leiden clustering.

```bash
# Fixed preprocessing
python PBMC/data_processing.py PBMC/data/pbmc3k_raw.h5ad \
  --output PBMC/data/notebook_scaled_preprocessed.h5ad \
  --qc-figure-dir PBMC/figures/notebook_scaled_qc

# PCA reference baseline
python PBMC/PCA.py PBMC/data/pbmc3k_raw.h5ad \
  --output PBMC/data/notebook_scaled_pca_baseline.h5ad \
  --figure-dir PBMC/figures/notebook_scaled_pca

# CSP chain with official initialization (1000 retained draws)
python PBMC/CSP_GS.py PBMC/data/notebook_scaled_pca_baseline.h5ad \
  --output PBMC/data/notebook_scaled_csp_official_d50_r0p4_n20000_b10000_t10_h50.h5ad \
  --figure-dir PBMC/figures/notebook_scaled_csp_official_d50_r0p4_n20000_b10000_t10_h50

# Summary report for the saved formal analysis
python -m jupyter nbconvert --to notebook --execute --inplace PBMC/PBMC.ipynb
```

Outputs include the downstream H5AD, a separate model NPZ with raw draws,
`H*`, RSP transforms, all 50 score columns, loading norms and diagnostics,
figures, and top-5 marker tables. `PBMC/PBMC.ipynb` summarizes the saved formal
results without hard-coding cluster counts or agreement metrics.

The saved `validation_status` is `review_required` when RSP is incomplete, ESS
is low, or every retained draw has `H* = H - 1`. Saturation means that the
truncation and native dimension posterior are not validated; it is not evidence
that the model found the correct number of factors. Do not select `theta_inf`,
`H`, or `alpha` by clustering performance.

PBMC scripts require Scanpy, AnnData, SciPy, pandas, scikit-learn, scikit-misc,
python-igraph, umap-learn, and matplotlib in addition to the `ess` and `rsp`
optional dependencies; these analysis dependencies are not required by the
core package.

## Citation

```bibtex
@article{legramanti2020bayesian,
  title   = {Bayesian cumulative shrinkage for infinite factorizations},
  author  = {Legramanti, Sirio and Durante, Daniele and Dunson, David B.},
  journal = {Biometrika},
  volume  = {107},
  number  = {3},
  pages   = {745--752},
  year    = {2020},
  doi     = {10.1093/biomet/asaa008}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
