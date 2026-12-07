"""
Visual sanity check for a mini-validation run.

Plots a handful of freshly computed points (from one of the
``array_job_mini_validation_*.sh`` jobs, merged with
``compile_dimensionality_results.py``) against a reference CSV with a denser
scan over the same parameter/deviation grid -- typically the full archived
results this branch deliberately excludes (``results/fixed_coefficients/
univariate_no_intercept.csv``, ``univariate_intercept.csv``, or
``results/results_dimensionality.csv``, wherever you kept them). If the
fresh points fall on the reference curve, the branch's code is reproducing
the same thing the full run did.

One subplot per (parameter, n_covariates) combination: x-axis is the scan
deviation, y-axis is the posterior CATE sample mean. For the univariate
designs n_covariates is always 1, so the grid is a single row of 4 panels
(one per parameter); for multivariate_intercept it's 4 rows x 5 columns (one
per n_covariates value actually present in the data).

Usage::

    python slurm/plot_mini_validation_check.py \\
        --experiment-design univariate_no_intercept \\
        --mini-csv results/mini_validation/univariate_no_intercept.csv \\
        --reference-csv results/fixed_coefficients/univariate_no_intercept.csv \\
        --output fig/mini_validation_univariate_no_intercept.png

The --reference-csv is optional; without it, only the fresh points are
plotted (useful as a plain smoke test when no archived comparison data is
at hand).
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import dimensionality_config as dc  # noqa: E402
from experiment_randomness import NO_INTERCEPT_SCAN_CENTERS  # noqa: E402


CENTERS_BY_DESIGN = {
    'univariate_no_intercept': NO_INTERCEPT_SCAN_CENTERS,
    'univariate_intercept': dc.SCAN_CENTERS,
    'multivariate_intercept': dc.SCAN_CENTERS,
}


def plot_mini_validation_check(
        experiment_design, mini_csv, reference_csv=None, output=None):
    centers = CENTERS_BY_DESIGN[experiment_design]
    params = list(centers)

    mini = pd.read_csv(mini_csv)
    reference = pd.read_csv(reference_csv) if reference_csv else None

    k_values = sorted(mini['n_covariates'].unique())
    if reference is not None:
        k_values = sorted(
            set(k_values) | set(reference['n_covariates'].unique()))

    n_rows, n_cols = len(params), len(k_values)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.2 * n_cols, 2.8 * n_rows), squeeze=False)

    for row, param in enumerate(params):
        center, step = centers[param]
        for col, k in enumerate(k_values):
            ax = axes[row][col]
            if reference is not None:
                ref_rows = reference[
                    (reference['Modified prior'] == param) &
                    (reference['n_covariates'] == k)].copy()
                if len(ref_rows):
                    ref_rows['deviation'] = (
                        ref_rows['New value of modified prior'] - center
                    ) / step
                    grouped = ref_rows.groupby(
                        'deviation')['Posterior CATE (sample mean)']
                    ax.plot(
                        grouped.mean().index, grouped.mean().values,
                        color='tab:blue', label='reference mean',
                        zorder=1)
                    ax.scatter(
                        ref_rows['deviation'],
                        ref_rows['Posterior CATE (sample mean)'],
                        color='tab:blue', alpha=0.15, s=10,
                        label='reference individual runs', zorder=1)

            mini_rows = mini[
                (mini['Modified prior'] == param) &
                (mini['n_covariates'] == k)].copy()
            if len(mini_rows):
                mini_rows['deviation'] = (
                    mini_rows['New value of modified prior'] - center
                ) / step
                ax.scatter(
                    mini_rows['deviation'],
                    mini_rows['Posterior CATE (sample mean)'],
                    color='tab:red', marker='*', s=90, zorder=5,
                    label='mini-validation')

            ax.set_title('{}, k={}'.format(param, k), fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel('deviation')
            if col == 0:
                ax.set_ylabel('Posterior CATE\n(sample mean)')

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc='upper center',
            ncol=len(labels), bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.suptitle(
        'Mini-validation check: {}'.format(experiment_design), y=1.06)
    fig.tight_layout()

    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=130, bbox_inches='tight')
        print('Saved:', output)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--experiment-design', required=True,
        choices=tuple(CENTERS_BY_DESIGN))
    parser.add_argument('--mini-csv', required=True)
    parser.add_argument(
        '--reference-csv',
        help='archived/full-scale results CSV for the same design, kept '
             'outside this branch (results/ is not tracked here); omit to '
             'plot the fresh points alone')
    parser.add_argument('--output', help='path to save the figure to')
    args = parser.parse_args()
    plot_mini_validation_check(
        args.experiment_design, args.mini_csv,
        reference_csv=args.reference_csv, output=args.output)
    if args.output is None:
        plt.show()
