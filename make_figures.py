"""
Generate the paper figures from the committed result schema.

Reads the result CSVs produced by the independent-data-design runs (see
README.md) and calls the existing plotting entry points in utils.py:

- Univariate (no-intercept and intercept): a per-prior 3x1 figure
  (E[Y|do(A)], CATE, Y outcome boxplot) and a 3x3 grid figure (mu_X, mu_A,
  N_E).
- Multivariate (intercept, k > 1): a per-prior posterior-CATE-vs-k figure
  and a per-prior grid of prior/posterior-CATE-vs-k panels, one panel per
  scanned prior value.

Output always goes to ./fig/ (hardcoded in utils.py's plotting functions)
and is not created by this script otherwise, so the directory is created
here if missing.

Note: utils.plot_all_cate_change() (the Delta-CATE-vs-X_o figure) is not
called here. It hardcodes its own scan centers (mu_Y center 0.0), which
match the no-intercept design's NO_INTERCEPT_SCAN_CENTERS but not the
intercept design's SCAN_CENTERS (mu_Y center 12.0, from dimensionality_config
.TRUE_SCM['alpha_mu_Y']). It can still be called directly for the
no-intercept CSV if needed.
"""
import argparse
from pathlib import Path

import dimensionality_config
import experiment_randomness
import utils


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--no-intercept-csv',
        default='results/fixed_coefficients/univariate_no_intercept.csv',
        help='Results CSV for the no-intercept design.')
    parser.add_argument(
        '--intercept-csv',
        default='results/fixed_coefficients/univariate_intercept.csv',
        help='Results CSV for the intercept design.')
    parser.add_argument(
        '--dimensionality-csv',
        default='results/results_dimensionality.csv',
        help='Consolidated results CSV for the multivariate design '
             '(see slurm/compile_dimensionality_results.py).')
    args = parser.parse_args()

    Path('./fig').mkdir(exist_ok=True)

    deviations = dimensionality_config.DENSE_DEVIATIONS
    threshold = dimensionality_config.DECISION_THRESHOLD

    designs = [
        ('univariate_no_intercept', args.no_intercept_csv,
         experiment_randomness.NO_INTERCEPT_SCAN_CENTERS),
        ('univariate_intercept', args.intercept_csv,
         dimensionality_config.SCAN_CENTERS),
    ]
    for scan_label, file_name, scan_centers in designs:
        print('Plotting {} from {}'.format(scan_label, file_name))
        utils.plot_all_combined(
            file_name=file_name, scan=scan_label,
            scan_centers=scan_centers, scan_deviations=deviations)
        utils.plot_combined_grid(
            file_name=file_name, scan=scan_label, threshold=threshold,
            scan_centers=scan_centers, scan_deviations=deviations)

    print('Plotting multivariate_intercept from {}'.format(
        args.dimensionality_csv))
    utils.plot_dimensionality(file_name=args.dimensionality_csv)
    utils.plot_dimensionality_improvement(file_name=args.dimensionality_csv)

    print('Figures written to ./fig/')


if __name__ == '__main__':
    main()
