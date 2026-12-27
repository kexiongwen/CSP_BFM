# Section 6.1 · CUSP simulations

These four scripts compare the native PPCA and standard normal starts for
the CUSP Gibbs sampler on two simulated covariance models. They use the
designs, seed lists and covariance reporting conventions of
`SRSR_GS/simulation_studies` at commit `5f42109`. This checkout contains
everything needed to run the study without the other repository.

## Run

From the repository root, use Python 3.12 or later. For the Linux GPU
benchmark, install the dependencies and check that JAX sees the GPU.

```bash
python -m pip install -r simulation_studies/requirements.txt
python -m pip install --no-deps -e .
python -c "import jax; print(jax.__version__, jax.devices())"
```

For a CPU-only check, install with `python -m pip install -e . "jax>=0.8.1"`.
Try a short run first. It uses the full data dimensions, one replication,
100 sweeps, 20 burn-in sweeps and 8 retained draws. These results only
check the pipeline.

```bash
python simulation_studies/run_experiment1_ppca_cusp.py --smoke
```

Run each of the four commands once for the full study. The target device
for comparable timings is a Tesla T4. Each command processes 50 datasets
and resumes from its own checkpoint if interrupted.

```bash
python simulation_studies/run_experiment1_ppca_cusp.py
python simulation_studies/run_experiment1_standard_normal_cusp.py
python simulation_studies/run_experiment2_ppca_cusp.py
python simulation_studies/run_experiment2_standard_normal_cusp.py
```

| Option | Effect |
|---|---|
| `--max-reps 2` | Run the first two replications, counting any already cached. Omit for all 50 in a full run. |
| `--results-dir PATH` | Write this one combination to PATH. Choose a separate directory for each script and for smoke checks. |
| `--allow-cpu` | Allow full-length chains on CPU. Short checks with `--smoke` already allow CPU. |

The corresponding environment variables are `CUSP_MAX_REPS`,
`CUSP_RESULTS_DIR` and `CUSP_ALLOW_CPU=1`. Run a single writer per directory.
The default output is `simulation_studies/results/experiment1_ppca_cusp/`
for the first command, and similarly for the other combinations. Short
runs use `results/smoke/`. To resume, repeat the command with the same
directory. The runner checks the configuration, device, JAX version and
saved seeds before reusing results. A smaller limit preserves all cached
replications and their contribution to the summary.

## Design

Both scenarios have 100 observations and five true factors. Scenario 1
has 1,956 variables in overlapping blocks of 500 and unit residual
variances. Scenario 2 has 1,000 variables and uses truth seed 12 once
for the entire study. Each loading is nonzero with probability 1/3, with
nonzero values drawn from U(0, 1). Noise variances follow U(0.1, 1).
The dataset seed in [seed.txt](seed.txt) also seeds the Gibbs sweeps.
Data generation draws scores first, then noise, with NumPy in float64.

- `ppca` uses the package rule `min(H - 1, numerical_rank - 1)` and
  the default `init_seed=2026` for conditional scale and score draws.
- `standard_normal` selects `official`, with the corresponding seed from
  [init_seed.txt](init_seed.txt). It starts loadings and scores independently.
  The first loading draw uses the initial scores and unit scales.

These are the native CUSP starts. The datasets are shared across methods,
but their starting loading matrices can differ. All chains use H = 50,
alpha = 5, a_theta = b_theta = 2, **theta_inf = 0.002**,
a_sigma = 1 and b_sigma = 0.3. The runner passes the simulated data
directly to `GS_CSP` without centering. Sampling uses float32 and JAX
matrix multiplication precision `highest`.

## Results

`checkpoint.json` stores each replication as soon as it finishes.
`summary.json` contains the run configuration, actual number of
replications and these statistics under `summary`. Every full chain
uses sweeps 10,010, 10,020, …, 20,000 after discarding 10,000 sweeps.

- **Covariance ESS** (`ess_nonzero_mean`, `ess_zero_mean`). Each retained
  draw contributes Σ = BBᵀ + diag(σ²). Compute ESS for each upper-triangle
  entry, including the diagonal, in float64 blocks. Geyer's initial
  monotone sequence caps ESS at the number of draws. Constant traces
  have undefined ESS and are omitted. Split by exact zeros in the true
  covariance. Within each group report min, 25th percentile, median,
  75th percentile, max, mean and population SD, then average each
  statistic across replications.
- **Relative covariance error** (`relative_covariance_error_mean`, `_sd`).
  Average the 1,000 covariance draws first. Divide the Frobenius norm
  of the difference from the true covariance by the norm of the truth.
- **Sampling seconds** (`sampling_sec_mean`, `_sd`). Time synchronized
  Gibbs chunks including burn-in. Initialization, compilation, host
  transfer and subsequent diagnostics are excluded. The existing driver
  field `runtime_sec` includes host transfer and is reported separately
  by the driver.

Error and time use the sample SD across replications (0 for one run).
Only covariance diagnostics are computed. The files do not contain raw
chains, per-loading statistics or column-strength diagnostics.

## Paired initialization discrepancy (Dis*)

[run_dis_star.py](run_dis_star.py) reruns the two starts on each dataset
to measure how much their covariance estimates differ. The historical
checkpoints store recovery errors and ESS summaries. Computing Dis*
requires both covariance matrices. On a new machine, copy the original
results directories and pass their parent as `--history-dir PATH`. The default is
`simulation_studies/results/`. The script leaves these files unchanged.

From the repository root, validate the historical checkpoints and any
saved progress without fitting or writing results.

```bash
python simulation_studies/run_dis_star.py --check-only
```

To run or resume both scenarios on a GPU, use the following command.

```bash
python simulation_studies/run_dis_star.py
```

Use `--scenario 1` or `--scenario 2` to select a scenario. `--max-reps N`
limits each scenario to its first N pairs, including completed pairs.
Both options still use the original 20,000 sweeps per chain. Prefer the
original Tesla T4 and JAX version for reproducibility. `--allow-cpu`
permits CPU runs. The existing `CUSP_MAX_REPS` and `CUSP_ALLOW_CPU`
environment variables also apply.

For each dataset the script fits PPCA first, then the standard normal
start (`official`). It averages all 1,000 retained covariance draws in
float64, skips ESS, and computes

\[
\operatorname{Dis}^* =
\frac{\|\hat\Sigma_{\rm PPCA} - \hat\Sigma_{\rm norm}\|_F}{\|\Sigma^*\|_F}.
\]

Each scenario writes to its own `experiment1_cusp/` or `experiment2_cusp/`
under `simulation_studies/dis_star_results/`. Set `--output-dir PATH`
or `CUSP_DIS_STAR_DIR` to choose another persistent directory. Use one
writer per scenario and keep the same environment when resuming.

- `ppca_pending.npz` temporarily stores the first covariance estimate.
  If the second fit is interrupted, resuming reuses the first estimate.
- `checkpoint.json` stores each completed pair, including both recovery
  errors and their historical comparisons. Differences exceeding
  `1e-10 + 1e-8 * historical_RE` trigger a warning.
- `summary.json` is produced after all 50 pairs. It reports
  `dis_star_mean`, `dis_star_sd` (sample SD across pairs),
  `re_mismatches` and `max_abs_re_diff`. Review any mismatches before
  combining the new results with the original tables.
