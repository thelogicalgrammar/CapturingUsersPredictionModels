# Capturing users' prediction models

Code for reproducing the univariate experiments (with and without an OLS
intercept in the prediction model) and the multivariate/dimensionality
experiments (varying the number of covariates) from:

> Otto Nyberg, Davide Tugnoli, Fausto Carcassi, Giovanni Cinà.
> **2-Step Agent: How a Bayesian Decision Maker Learns from AI-Decision
> Support.** NeurIPS 2026. [arXiv:2602.21889](https://arxiv.org/abs/2602.21889)

## Package layout
- `experiment.py`: driver for the univariate experiment **without** an
  intercept in the prediction model (agent model:
  `single_prediction_no_intercept_agent_model.py`). Also usable as a basic
  walk-through of how to run a single experiment.
- `experiment_dimensionality.py`: driver for the intercept prediction model.
  Covers the univariate experiment with an intercept when run with
  `n_covariates=1` (`--experiment-design univariate_intercept`), and the
  multivariate experiment when run with `n_covariates > 1`
  (`--experiment-design multivariate_intercept`).
- `experiment_series.py`: convenience wrapper for running a local,
  sequential parameter sweep with `experiment.py` instead of via SLURM.
- `single_prediction_collapsed_agent_model.py`: the agent's Bayesian update
  model (`A_inf` in the paper) with the structural coefficients N_b/N_d
  marginalized out analytically ("collapsed" likelihood). Base class for
  `single_prediction_no_intercept_agent_model.py`.
- `scm.py`: the data-generating structural causal model (`A_hist`/the true
  generating process for `A_inf`).
- `distributions.py`: custom PyMC distributions (`FoldedNormal`,
  `NoncentralChiSquared`) used by the collapsed agent model.
- `dimensionality_config.py`, `experiment_randomness.py`: shared
  configuration and reproducible-seeding utilities used by both experiment
  drivers and by the SLURM manifest generators.
- `utils.py`: result-file I/O and plotting helpers.
- `make_figures.py`: generates the univariate paper figures (per-prior
  combined figures and the 3x3 grid figure) from the two result CSVs,
  for both the no-intercept and intercept designs. See "Figures" below.
- `tests/`: unit tests and manual Monte Carlo validation scripts for the
  various parts of the model.

## Quickstart
Run `python experiment.py N_E_mu 17 80` to draw posterior samples given that
the agent has default priors with the exception of `N_E_mu`, which takes
value 17, and `X_o` takes value 80. This uses the no-intercept agent model.

## Documentation
Build the docs locally with:
```
pip install -r docs/requirements.txt
sphinx-build docs docs/_build/html
```
then open `docs/_build/html/index.html`.

## Tests
```
python -m pytest tests/
```
A few scripts under `tests/` are manual Monte Carlo validations rather than
pytest cases (they can take a while to run):
```
python -m tests.validate_single_prediction_collapsed --help
```
`tests/test_independent_data_design.py` covers the manifest generator for
all three designs, including `multivariate_intercept`.

## Figures
Once `results/fixed_coefficients/univariate_no_intercept.csv`,
`univariate_intercept.csv`, and `results/results_dimensionality.csv` exist
(from the SLURM runs below; the first two merged across the array-job
output, the last via `compile_dimensionality_results.py`), generate all of
the paper's figures with:
```
python make_figures.py
```
Figures are written to `./fig/` (created if missing; not tracked in this
repo, like `results/`). Pass `--no-intercept-csv`/`--intercept-csv`/
`--dimensionality-csv` to point at result files in a different location.

## Reproducing the paper's results via SLURM
The committed results were generated with the **independent-data design**:
every run gets its own independently-seeded historical dataset and observed
patient (as opposed to the `experiment.py`/`array_job.sh` quickstart path
below, which reuses one shared seed per parameter value and still works,
but isn't what produced the paper's numbers).

1. Generate the manifests:
   ```
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design univariate_no_intercept \
       --output slurm/tmp/parameters_univariate_no_intercept.txt
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design univariate_intercept \
       --output slurm/tmp/parameters_univariate_intercept.txt
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design multivariate_intercept \
       --output slurm/tmp/parameters_multivariate_intercept.txt
   ```
2. Submit the array jobs:
   ```
   sbatch slurm/array_job_univariate_no_intercept.sh
   sbatch slurm/array_job_univariate_intercept.sh
   sbatch slurm/array_job_multivariate_intercept.sh
   ```
   Set each script's `#SBATCH --array=` to 1/4 of the number of lines in its
   manifest, rounded up: 3050 for each univariate design's 4-prior x
   61-deviation x 50-replicate grid (`--array=0-3049`), 2250 for the
   multivariate design's 4-prior x 9-deviation x 5-k x 50-replicate grid
   (`--array=0-2249`).
3. All three designs write one CSV per run (not appended to a shared
   file — see each array-job script's `--output-dir`: `results/
   univariate_no_intercept_runs`, `results/univariate_intercept_runs`,
   `results/dim_runs`). Keeping these separate matters: the no-intercept
   and intercept designs build per-run filenames from param/value/replicate
   alone (no design prefix), and the intercept and multivariate designs
   share the same driver (`experiment_dimensionality.py`), so writing any
   two of them to the same directory either collides or mixes designs
   together. Once a design's jobs finish, merge its per-run CSVs with
   `slurm/compile_dimensionality_results.py` (it only globs and
   concatenates `results_*.csv` files, so it works unchanged for any
   design's output directory):
   ```
   python slurm/compile_dimensionality_results.py \
       --runs-dir results/univariate_no_intercept_runs \
       --output results/fixed_coefficients/univariate_no_intercept.csv
   python slurm/compile_dimensionality_results.py \
       --runs-dir results/univariate_intercept_runs \
       --output results/fixed_coefficients/univariate_intercept.csv
   python slurm/compile_dimensionality_results.py \
       --runs-dir results/dim_runs \
       --output results/results_dimensionality.csv
   ```

### Mini-validation: a small cluster smoke test
`slurm/array_job_mini_validation_*.sh` run a much smaller grid through the
same code path as the full reproduction above (5 deviations spanning each
design's range, all 4 parameters, 10 replicates for the univariate designs
or all 5 `n_covariates` values x 2 replicates for the multivariate design —
200 runs each, 600 total), meant for a quick independent check that this
branch's code still produces results consistent with the full archived
results, not to reproduce the paper's figures.

1. Generate the manifests:
   ```
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design univariate_no_intercept \
       --output slurm/tmp/mini_validation_no_intercept.txt \
       --deviations -30 -15 0 15 30 --replicates 0-9
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design univariate_intercept \
       --output slurm/tmp/mini_validation_intercept.txt \
       --deviations -30 -15 0 15 30 --replicates 0-9
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design multivariate_intercept \
       --output slurm/tmp/mini_validation_multivariate.txt \
       --deviations -20 -10 0 10 20 --n-covariates 2 4 8 16 32 \
       --replicates 0-1
   ```
2. Submit the array jobs (each is `--array=0-49`, i.e. 200 runs / 4 per
   task):
   ```
   sbatch slurm/array_job_mini_validation_no_intercept.sh
   sbatch slurm/array_job_mini_validation_intercept.sh
   sbatch slurm/array_job_mini_validation_multivariate.sh
   ```
3. Merge each design's per-run output (written under
   `results/mini_validation/<design>/`) with `compile_dimensionality_
   results.py`, same as the full-scale runs:
   ```
   python slurm/compile_dimensionality_results.py \
       --runs-dir results/mini_validation/univariate_no_intercept \
       --output results/mini_validation/univariate_no_intercept.csv
   python slurm/compile_dimensionality_results.py \
       --runs-dir results/mini_validation/univariate_intercept \
       --output results/mini_validation/univariate_intercept.csv
   python slurm/compile_dimensionality_results.py \
       --runs-dir results/mini_validation/multivariate_intercept \
       --output results/mini_validation/multivariate_intercept.csv
   ```
4. Visually compare each merged file against the full archived results for
   the same design (kept outside this branch, since `results/` isn't
   tracked here) with `slurm/plot_mini_validation_check.py`:
   ```
   python slurm/plot_mini_validation_check.py \
       --experiment-design univariate_no_intercept \
       --mini-csv results/mini_validation/univariate_no_intercept.csv \
       --reference-csv path/to/fixed_coefficients/univariate_no_intercept.csv \
       --output fig/mini_validation_univariate_no_intercept.png
   ```
   One subplot per (parameter, `n_covariates`) combination; the mini-run
   points (red stars) should fall on the reference curve. Drop
   `--reference-csv` to just plot the fresh points on their own.

### Simpler, non-reproducing quickstart path
`generate_parameter_file.py` + `array_job.sh` + `completion_check.py` still
work for ad hoc single-seed sweeps (the same path the Quickstart command
above belongs to), via:
```
python slurm/generate_parameter_file.py
sbatch slurm/array_job.sh
```
