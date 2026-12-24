# Shared decomposition for the loading update

The thin SVD reduced median time per Gibbs sweep by a factor of **4.25**
on Demo 1, **3.54** on Demo 2 and **1.35** on PBMC. The Gram matrix EVD
had the lowest median sweep time, but lost more accuracy when the design
was ill-conditioned. The sampler uses the thin SVD with the original
batched Cholesky solve as a fallback.

## Timing

Each entry shows the median [minimum–maximum] in milliseconds over five
timed runs on an arm64 CPU with JAX 0.11.2 and float32 arrays. Speedup is
the ratio of median sweep times relative to Cholesky.

| Input | Loading method | Loading update (ms) | Full sweep (ms) | Speedup |
|---|---|---:|---:|---:|
| Demo 1 | Cholesky | 21.10 [20.75–21.89] | 33.90 [32.75–34.74] | 1.00× |
| Demo 1 | Thin SVD | 3.86 [2.84–5.74] | 7.97 [7.30–9.67] | 4.25× |
| Demo 1 | Gram EVD | 3.96 [3.53–4.16] | 7.28 [7.25–8.06] | 4.66× |
| Demo 2 | Cholesky | 15.27 [14.85–19.83] | 19.59 [19.04–20.01] | 1.00× |
| Demo 2 | Thin SVD | 4.00 [2.88–4.21] | 5.54 [4.72–5.79] | 3.54× |
| Demo 2 | Gram EVD | 3.16 [2.33–4.10] | 5.23 [4.75–5.98] | 3.74× |
| PBMC | Cholesky | 23.39 [23.01–24.41] | 56.06 [53.81–61.66] | 1.00× |
| PBMC | Thin SVD | 19.36 [17.43–29.51] | 41.39 [39.31–45.13] | 1.35× |
| PBMC | Gram EVD | 11.68 [11.28–11.99] | 33.60 [32.26–34.80] | 1.67× |

- The simulations used the data cells of [Demo 1](demo1.ipynb) and
  [Demo 2](demo2.ipynb) with seeds 1 and 2. PBMC used
  [load_baseline_input](../PBMC/data_processing.py) with the shared LH_BFM
  `notebook_scaled_pca_baseline.h5ad`. Input shapes were (100, 1956),
  (100, 1000) and (2638, 2000), respectively.
- All methods used the same driver, official initialization, `H=50`,
  `init_seed=2026` and the default hyperparameters. The Gibbs seed was
  2025 for the simulations and 2026 for PBMC. Each method had its own JIT
  cache and one warm-up run. The order rotated between timed runs.
- Each loading timing averaged 20 synchronized JIT calls at the same initial
  state with different keys. Full sweep times used the driver's
  `runtime_sec / 60` over 60 sweeps, discarding 30 and keeping every tenth
  subsequent draw. The scan compiles before timing. These short runs
  measure computational cost only. They cannot establish convergence or ESS.

## Conditional accuracy

For a design $A=\eta^\top W$, the EVD comparison diagonalized $A^\top A$.
It rotated $A^\top X$ into the eigenbasis and divided each coordinate by
the corresponding eigenvalue plus the row noise variance. The thin SVD
works directly with $A$ and avoids squaring the design condition number.

The table reports the largest absolute error over 20 designs at each
condition number. Mean errors are in units of the reference marginal
standard deviation. Each covariance error is divided by the product of
the two reference standard deviations.

| Condition number of A | Method | Mean error | Covariance error |
|---:|---|---:|---:|
| 3 | Cholesky | 3.46e-5 | 8.29e-7 |
| 3 | Thin SVD | 4.37e-5 | 1.32e-6 |
| 3 | Gram EVD | 7.73e-5 | 1.70e-6 |
| 100 | Cholesky | 1.40e-2 | 6.37e-4 |
| 100 | Thin SVD | 3.38e-4 | 5.64e-6 |
| 100 | Gram EVD | 3.08e-2 | 9.73e-4 |
| 500 | Cholesky | 1.12e-1 | 5.00e-3 |
| 500 | Thin SVD | 4.26e-4 | 8.00e-6 |
| 500 | Gram EVD | 1.15e-1 | 5.38e-3 |

The stress test used NumPy's `default_rng(24)` with $n=64$, $H=6$, $p=5$
and unit prior scales. Left and right singular vectors came from reduced QR
of independent standard normal matrices. Singular values ranged geometrically
from 10 to 10 divided by the target condition number. Each design used a
fresh standard normal data matrix and five noise variances geometrically
spaced from 0.001 to 1. All inputs were rounded to float32 first.

Zero noise recovered the conditional mean. Basis probes at zero data
recovered the noise transformation for each row. The reference solved
the original row precision systems in float64. The
[regression tests](../tests/test_gaussian_conditionals.py) also check
cross-row independence and numerical fallbacks.
