# Capturing users' prediction models

Code for reproducing the univariate experiments (with and without an OLS
intercept in the prediction model) from:

> Otto Nyberg, Davide Tugnoli, Fausto Carcassi, Giovanni Cinà.
> **2-Step Agent: How a Bayesian Decision Maker Learns from AI-Decision
> Support.** NeurIPS 2026. [arXiv:2602.21889](https://arxiv.org/abs/2602.21889)

The multivariate/dimensionality experiments (varying the number of
covariates) are reported in the same paper but reproduced from a separate
branch, which shares some code with this one.

## Package layout
- `experiment.py`: driver for the univariate experiment **without** an
  intercept in the prediction model (agent model:
  `single_prediction_no_intercept_agent_model.py`). Also usable as a basic
  walk-through of how to run a single experiment.
- `experiment_dimensionality.py`: driver that also covers the univariate
  experiment **with** an intercept, when run with `n_covariates=1`
  (`--experiment-design univariate_intercept`); the rest of this file's
  functionality (`n_covariates > 1`) belongs to the multivariate branch.
- `experiment_series.py`: convenience wrapper for running a local,
  sequential parameter sweep with `experiment.py` instead of via SLURM.
- `single_prediction_collapsed_agent_model.py`: the agent's Bayesian update
  model (`A_inf` in the paper) with the structural coefficients N_b/N_d
  marginalized out analytically ("collapsed" likelihood). Base class for
  `single_prediction_no_intercept_agent_model.py`.
- `agent_model.py`: an earlier, more directly-parameterized formulation of
  the same agent model (`ScalarAgentModel`/`MultivariateAgentModel`), kept
  for `tests/validate_agent_model.py`'s cross-check against this file's
  low-dimensional reduction. Not used by the experiment drivers above.
- `scm.py`: the data-generating structural causal model (`A_hist`/the true
  generating process for `A_inf`).
- `distributions.py`: custom PyMC distributions (`FoldedNormal`,
  `NoncentralChiSquared`) used by the collapsed agent model.
- `dimensionality_config.py`, `experiment_randomness.py`: shared
  configuration and reproducible-seeding utilities used by both experiment
  drivers and by the SLURM manifest generators.
- `utils.py`: result-file I/O and plotting helpers.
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
python -m tests.validate_agent_model
```

## Reproducing the paper's results via SLURM
The committed results were generated with the **independent-data design**:
every run gets its own independently-seeded historical dataset and observed
patient (as opposed to the `experiment.py`/`array_job.sh` quickstart path
below, which reuses one shared seed per parameter value and still works,
but isn't what produced the paper's numbers).

1. Generate the two manifests:
   ```
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design univariate_no_intercept \
       --output slurm/tmp/parameters_univariate_no_intercept.txt
   python slurm/generate_independent_data_parameter_file.py \
       --experiment-design univariate_intercept \
       --output slurm/tmp/parameters_univariate_intercept.txt
   ```
2. Submit both array jobs:
   ```
   sbatch slurm/array_job_univariate_no_intercept.sh
   sbatch slurm/array_job_univariate_intercept.sh
   ```
   Set each script's `#SBATCH --array=` to 1/4 of the number of lines in its
   manifest, rounded up (3050 for the default 4-prior x 61-deviation x
   50-replicate grid, i.e. `--array=0-3049`).

### Simpler, non-reproducing quickstart path
`generate_parameter_file.py` + `array_job.sh` + `completion_check.py` still
work for ad hoc single-seed sweeps (the same path the Quickstart command
above belongs to), via:
```
python slurm/generate_parameter_file.py
sbatch slurm/array_job.sh
```
