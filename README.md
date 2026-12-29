# CSP_JAX

CSP_JAX is a Python package for Bayesian factor analysis with JAX. Use it to
estimate how many factors explain the relationships among your variables,
which variables load on each factor, and the covariance between variables.

## Install

Use Python 3.12 or later. From the repository root, run

```bash
python -m pip install -e .
```

## Fit a model

Pass a numeric matrix `X` with one observation per row and one variable per
column. This example generates 200 observations of 10 variables from two
underlying factors. Replace `X` with your own data to fit the same model.

```python
import numpy as np
from CSP_JAX import GibbsCSP

rng = np.random.default_rng(42)
factors = rng.normal(size=(200, 2))
X = np.repeat(factors, 5, axis=1) + rng.normal(scale=0.5, size=(200, 10))

model = GibbsCSP(H=6, center=True, seed=2025, verbose=False).fit(X)

print(model.n_factors())       # Estimated number of active factors
print(model.h_star_summary())  # Mean, median and 95% credible interval
print(model.Sigma_mc_.shape)   # Covariance matrix shape (10, 10)
```

Choose `H` larger than the number of factors you expect. With `H=6`, the
model can select up to five active factors. In this example it finds two.
Use `center=True` to subtract each column's mean, or leave it off if your
data are already centered.

Use `model.Sigma_mc_` for the estimated covariance matrix and
`model.sigma2_hat_` for each variable's noise variance. To compare factor
loadings across variables, align the draws first.

```python
model.align_factors()
print(model.B_hat_)  # Rows are variables, columns are factors
```

## Examples

To run the two simulation notebooks, install the optional dependencies
and open JupyterLab. The `rsp` extra enables factor alignment for `H > 7`.

```bash
python -m pip install -e ".[ess,rsp]" jupyterlab matplotlib
jupyter lab
```

- [Demo 1](demos/demo1.ipynb) fits a model to overlapping groups of variables.
- [Demo 2](demos/demo2.ipynb) fits a model with sparse loadings and different noise levels across variables.
- [PBMC3k](PBMC/PBMC.ipynb) shows an application to single-cell gene expression data.
- [Section 6.1 simulations](simulation_studies/README.md) compare the CUSP covariance estimates from PPCA and standard normal starts.
- [Section 6.2 TCGA-PANCAN study](data/README.md) compares PPCA and standard normal starts for CUSP on the same 50 train/test splits as SRSR and Vanilla.

Based on [Legramanti, Durante and Dunson (2020)](https://doi.org/10.1093/biomet/asaa008).
Released under the [MIT License](LICENSE).
