"""
Functions for writing results to file, for reading
results from said file, and for plotting results.
"""
import ast
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator
import seaborn as sns

from dimensionality_config import SCAN_CENTERS


# Single source of truth for the results schema: (dict key, display header)
# pairs, in column order. Both the CSV header row and the row-writing key
# order are derived from this list, so they can't drift apart.
RESULT_COLUMNS = [
    ('experiment_id', 'Experiment ID'),
    ('time_stamp', 'Time Stamp'),
    ('X_o', 'X_o'),
    ('pred_o', 'pred_o'),
    ('modified_prior', 'Modified prior'),
    ('modified_prior_value', 'New value of modified prior'),
    ('threshold', 'Threshold'),
    ('true_CATE_mean', 'True CATE (sample mean)'),
    ('prior_CATE_mean', 'Prior CATE (sample mean)'),
    ('posterior_CATE_mean', 'Posterior CATE (sample mean)'),
    ('true_CATE_std', 'True CATE Standard Deviation (sample estimate)'),
    ('prior_CATE_std', 'Prior CATE Standard Deviation (sample estimate)'),
    ('posterior_CATE_std', 'Posterior CATE Standard Deviation (sample estimate)'),
    ('true_CATE_mu', 'True CATE (mu)'),
    ('prior_CATE_mu', 'Prior CATE (mu)'),
    ('prior_treatment', 'prior_treatment'),
    ('posterior_treatment', 'posterior_treatment'),
    ('true_best_treatment', 'true_best_treatment'),
    ('prior_decision_correct', 'prior_decision_correct'),
    ('posterior_decision_correct', 'posterior_decision_correct'),
    ('decision_changed', 'decision_changed'),
    ('frac_correct_prior_decision', 'frac_correct_prior_decision'),
    ('frac_correct_posterior_decision', 'frac_correct_posterior_decision'),
    ('frac_correct_true_best_treatment', 'frac_correct_true_best_treatment'),
    ('Y_mean_prior_treatment', 'Y_mean_prior_treatment'),
    ('Y_mean_posterior_treatment', 'Y_mean_posterior_treatment'),
    ('Y_mean_true_best_treatment', 'Y_mean_true_best_treatment'),
    ('potential_outcome_A1_mean', 'potential_outcome_A1_mean'),
    ('potential_outcome_A1_std', 'potential_outcome_A1_std'),
    ('potential_outcome_A0_mean', 'potential_outcome_A0_mean'),
    ('potential_outcome_A0_std', 'potential_outcome_A0_std'),
    ('plate_size', 'Plate Size'),
    ('A1_treatment', 'A1_treatment'),
    ('A0_treatment', 'A0_treatment'),
    ('agent_priors', 'Agent Priors'),
    ('scm_noise_parameters', 'SCM Noise Parameters'),
    ('scm_constants', 'SCM Constants'),
    ('running_time', 'Running Time'),
    # Design-specific provenance is part of the shared, versioned schema.
    # Drivers that do not provide these fields retain a missing value.
    ('result_schema_version', 'result_schema_version'),
    ('experiment_design', 'experiment_design'),
    ('experimental_unit', 'experimental_unit'),
    ('replicate_id', 'replicate_id'),
    ('patient_id', 'patient_id'),
    ('data_seed', 'data_seed'),
    ('sampler_seed', 'sampler_seed'),
    ('sampler_stream_key', 'sampler_stream_key'),
    ('observation_seed_scheme', 'observation_seed_scheme'),
    ('fit_intercept', 'fit_intercept'),
    ('source_row', 'source_row'),
    ('historical_data_sha256', 'historical_data_sha256'),
    ('prediction_model_intercept', 'prediction_model_intercept'),
    ('max_rhat', 'max(R-hat)'),
    ('min_ess_bulk', 'min(ESS), bulk'),
    ('min_ess_tail', 'min(ESS), tail'),
    ('n_divergences', 'Divergences'),
    ('pri_X_mean', 'pri_X_mean'),
    ('pri_A_mean', 'pri_A_mean'),
    ('pri_Y_mean', 'pri_Y_mean'),
    ('pri_X_std', 'pri_X_std'),
    ('pri_A_std', 'pri_A_std'),
    ('pri_Y_std', 'pri_Y_std'),
    ('pri_X_skew', 'pri_X_skew'),
    ('pri_A_skew', 'pri_A_skew'),
    ('pri_Y_skew', 'pri_Y_skew'),
    ('pri_X_kurtosis', 'pri_X_kurtosis'),
    ('pri_A_kurtosis', 'pri_A_kurtosis'),
    ('pri_Y_kurtosis', 'pri_Y_kurtosis'),
    ('post_X_mean', 'post_X_mean'),
    ('post_A_mean', 'post_A_mean'),
    ('post_Y_mean', 'post_Y_mean'),
    ('post_X_std', 'post_X_std'),
    ('post_A_std', 'post_A_std'),
    ('post_Y_std', 'post_Y_std'),
    ('post_X_skew', 'post_X_skew'),
    ('post_A_skew', 'post_A_skew'),
    ('post_Y_skew', 'post_Y_skew'),
    ('post_X_kurtosis', 'post_X_kurtosis'),
    ('post_A_kurtosis', 'post_A_kurtosis'),
    ('post_Y_kurtosis', 'post_Y_kurtosis'),
    ('expected_prior_outcome_A1_mean', 'expected_prior_outcome_A1_mean'),
    ('expected_prior_outcome_A1_std', 'expected_prior_outcome_A1_std'),
    ('expected_prior_outcome_A0_mean', 'expected_prior_outcome_A0_mean'),
    ('expected_prior_outcome_A0_std', 'expected_prior_outcome_A0_std'),
    ('expected_posterior_outcome_A1_mean', 'expected_posterior_outcome_A1_mean'),
    ('expected_posterior_outcome_A1_std', 'expected_posterior_outcome_A1_std'),
    ('expected_posterior_outcome_A0_mean', 'expected_posterior_outcome_A0_mean'),
    ('expected_posterior_outcome_A0_std', 'expected_posterior_outcome_A0_std'),
    # Posterior parameter summaries (mean/std/skew/kurtosis of trace.posterior)
    # Scalar parameters
    ('param_N_E_mean',          'param_N_E_mean'),
    ('param_N_E_std',           'param_N_E_std'),
    ('param_N_E_skew',          'param_N_E_skew'),
    ('param_N_E_kurtosis',      'param_N_E_kurtosis'),
    ('posterior_negative_sign_probability', 'Posterior P(N_E < 0)'),
    ('param_alpha_mu_A_mean',   'param_alpha_mu_A_mean'),
    ('param_alpha_mu_A_std',    'param_alpha_mu_A_std'),
    ('param_alpha_mu_A_skew',   'param_alpha_mu_A_skew'),
    ('param_alpha_mu_A_kurtosis', 'param_alpha_mu_A_kurtosis'),
    ('param_alpha_sigma_A_mean',  'param_alpha_sigma_A_mean'),
    ('param_alpha_sigma_A_std',   'param_alpha_sigma_A_std'),
    ('param_alpha_sigma_A_skew',  'param_alpha_sigma_A_skew'),
    ('param_alpha_sigma_A_kurtosis', 'param_alpha_sigma_A_kurtosis'),
    ('param_alpha_mu_Y_mean',   'param_alpha_mu_Y_mean'),
    ('param_alpha_mu_Y_std',    'param_alpha_mu_Y_std'),
    ('param_alpha_mu_Y_skew',   'param_alpha_mu_Y_skew'),
    ('param_alpha_mu_Y_kurtosis', 'param_alpha_mu_Y_kurtosis'),
    ('param_alpha_sigma_Y_mean',  'param_alpha_sigma_Y_mean'),
    ('param_alpha_sigma_Y_std',   'param_alpha_sigma_Y_std'),
    ('param_alpha_sigma_Y_skew',  'param_alpha_sigma_Y_skew'),
    ('param_alpha_sigma_Y_kurtosis', 'param_alpha_sigma_Y_kurtosis'),
    # Vector parameters, k=1 (no dimension index)
    ('param_alpha_mu_X_mean',   'param_alpha_mu_X_mean'),
    ('param_alpha_mu_X_std',    'param_alpha_mu_X_std'),
    ('param_alpha_mu_X_skew',   'param_alpha_mu_X_skew'),
    ('param_alpha_mu_X_kurtosis', 'param_alpha_mu_X_kurtosis'),
    ('param_alpha_sigma_X_mean',  'param_alpha_sigma_X_mean'),
    ('param_alpha_sigma_X_std',   'param_alpha_sigma_X_std'),
    ('param_alpha_sigma_X_skew',  'param_alpha_sigma_X_skew'),
    ('param_alpha_sigma_X_kurtosis', 'param_alpha_sigma_X_kurtosis'),
    ('param_N_b_mean',   'param_N_b_mean'),
    ('param_N_b_std',    'param_N_b_std'),
    ('param_N_b_skew',   'param_N_b_skew'),
    ('param_N_b_kurtosis', 'param_N_b_kurtosis'),
    ('param_N_d_mean',   'param_N_d_mean'),
    ('param_N_d_std',    'param_N_d_std'),
    ('param_N_d_skew',   'param_N_d_skew'),
    ('param_N_d_kurtosis', 'param_N_d_kurtosis'),
    # Sampler settings make each result row self-describing.
    ('n_draws',       'n_draws'),
    ('n_tune',        'n_tune'),
    ('n_chains',      'n_chains'),
    ('target_accept', 'target_accept'),
]


def write_results_to_file(result_dict, file_name='results.csv', path='./results/'):
    """
    Function for writing results to file.

    Existing files must have exactly the same header as the row being
    appended. A schema mismatch raises ``ValueError`` instead of producing a
    malformed CSV.

    Args:
        result_dict [dict]: Dict of results to store.
        file_name (str): Name of file to write results to.
        path (str): Path where to store result file.
    """
    # Check for existence of folder. Create if it does not exist.
    Path(path).mkdir(parents=True, exist_ok=True)
    full_path = path + file_name

    # Callers with multivariate (k > 1) predictive summaries (e.g.
    # pri_X_0_mean, pri_X_1_mean, ...) pass extra keys not covered by
    # RESULT_COLUMNS. Append them as dynamic columns, using the key itself
    # as the header text since there's no pretty name for them. Assumes a
    # given results file is only ever appended to with a consistent key
    # set (e.g. constant n_covariates).
    fixed_keys = {key for key, _ in RESULT_COLUMNS}
    extra_keys = sorted(key for key in result_dict if key not in fixed_keys)
    columns = RESULT_COLUMNS + [(key, key) for key in extra_keys]
    fieldnames = [key for key, _ in columns]

    row = {key: result_dict.get(key, float('nan')) for key in fieldnames}

    file_is_new = not Path(full_path).exists()
    if not file_is_new:
        with open(full_path, newline='') as existing_file:
            existing_header = next(csv.reader(existing_file), None)
        expected_header = [display_name for _, display_name in columns]
        if existing_header != expected_header:
            raise ValueError(
                "existing results file has a different schema: {}".format(
                    full_path))
    with open(full_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL,
                                lineterminator='\n')
        if file_is_new:
            writer.writerow(dict(columns))  # Header row, using display names.
        writer.writerow(row)
    print("Results saved to {}".format(full_path))


def load_results(file_name='./results/results.csv'):
    """
    Load the results CSV and group rows by modified prior name.

    Each row in the CSV represents one experiment run. The returned dict
    maps each unique value of the 'Modified prior' column to a DataFrame
    containing all runs for that prior, sorted by 'New value of modified
    prior'.

    Args:
        file_name (str): Path and file name of the results CSV.

    Returns:
        dict[str, pd.DataFrame]: One DataFrame per modified prior name.
    """
    df = pd.read_csv(file_name)
    return {
        name: group.sort_values('New value of modified prior').reset_index(drop=True)
        for name, group in df.groupby('Modified prior')
    }


def _mixture_moments(df, group_col, mean_col, std_col):
    """Return moments of an equally weighted empirical mixture.

    Each row represents one observed patient and stores the mean and standard
    deviation of that patient's predictive distribution.  The aggregate
    variance follows the law of total variance,

    ``E[Var(Y | patient)] + Var(E[Y | patient])``.
    """
    rows = []
    for value, group in df.groupby(group_col, sort=True):
        means = pd.to_numeric(group[mean_col], errors='coerce').to_numpy(
            dtype=float)
        stds = pd.to_numeric(group[std_col], errors='coerce').to_numpy(
            dtype=float)
        if (not np.isfinite(means).all() or
                not np.isfinite(stds).all() or (stds < 0).any()):
            raise ValueError(
                'non-finite mean or invalid standard deviation for {}'
                .format(value))
        mean = means.mean()
        variance = np.mean(stds ** 2 + means ** 2) - mean ** 2
        # Floating-point cancellation can make an exact zero slightly
        # negative; a materially negative variance is a data error.
        tolerance = np.finfo(float).eps * max(
            1.0, np.mean(stds ** 2 + means ** 2)) * 16
        if variance < -tolerance:
            raise ValueError(
                'negative mixture variance for {}'.format(value))
        rows.append((value, mean, np.sqrt(max(variance, 0.0))))
    return pd.DataFrame(
        rows, columns=[group_col, 'mean', 'std']).set_index(group_col)


def plot_CATE_for_var(var, mean_of_x, std_of_x, x_label, file_name,
                      x_lim, y_lim, scan):
    """
    Args:
        var (str): Name of modified prior variable.
        mean_of_x (float): Mean of horizontal scale (x) to center on.
        std_of_x (float): Standard deviation of the horizontal scale (x).
            Used for normalizing plot.
        x_label (str): Label that will be visible under the x-axis.
        file_name (str): File name and path of the result file.
        x_lim ((float, float)): +-Limits of horizontal axis.
        y_lim ((float, float)): +-Limits of vertical axis.
    """
    fields = [
        ('Prior CATE (sample mean)',
         'Prior CATE Standard Deviation (sample estimate)'),
        ('Posterior CATE (sample mean)',
         'Posterior CATE Standard Deviation (sample estimate)'),
        ('True CATE (sample mean)',
         'True CATE Standard Deviation (sample estimate)'),
    ]
    label_names = ['Without ML-DS', 'With ML-DS', 'True value']
    threshold = 5

    df = load_results(file_name)[var]
    summaries = [
        _mixture_moments(
            df, 'New value of modified prior', mean_col, std_col)
        for mean_col, std_col in fields
    ]

    if std_of_x is not None:
        x = (summaries[0].index.values - mean_of_x) / std_of_x
    else:
        x = summaries[0].index.values

    fig, ax = plt.subplots()
    for (mean_col, _std_col), summary, label_name in zip(
            fields, summaries, label_names):
        y = summary['mean'].values
        yerr = summary['std'].values
        ax.plot(x, y)
        ax.fill_between(x, y + yerr, y - yerr, alpha=0.2, label=label_name)
        if mean_col == 'Posterior CATE (sample mean)':
            y_post, yerr_post = y, yerr
        elif mean_col == 'True CATE (sample mean)':
            y_true = y

    mask = (y_true > y_post - yerr_post) & (y_true < y_post + yerr_post)
    ax.fill_between(x, 0, 1, where=mask, transform=ax.get_xaxis_transform(),
                    color='lightgray', alpha=.4)
    ax.axhline(y=threshold, linestyle='--', color='black', label='Treatment threshold')
    if x_lim is not None:
        plt.xlim(x_lim)
        plt.ylim(y_lim)
    plt.legend()
    plt.xlabel(x_label)
    plt.ylabel('CATE')
    plt.savefig('./fig/{}_CATE_{}.pdf'.format(scan, var))


def plot_CATEs(file_name='./results/results_18_2.csv'):
    """
    Function for plotting CATEs.
    
    Args:
        file_name (str): Path and name of result file.
    """
    scans = ['wide', 'focused']
    var_names = ['mu_X', 'N_E_mu', 'mu_Y', 'mu_A']
    mean_of_vars = [80.0, None, 0.0, 2.0]
    std_of_vars = [10, None, 0.1, 1]  # N_E does not really have a variance.
    # Limits for wide scan results:
    x_lim_arrays = [[(-30, 30), (-.5, 2.5), (-30, 30), (-30, 30)],
                    [(-3, 3), (.7, 1.3), (-3, 3), (-3, 3)]]  # This second for focused plots
    y_lims = [(None, None), (-30, 50), (-15, 35), (None, None)]
    x_labels = ['Deviation of prior belief $\\alpha_{\\mu_X}$ from $\\mu_X$ in units of SD ($\\alpha_{\\sigma_X}$)',
                'Prior belief on $N_E$',
                'Deviation of prior belief $\\alpha_{\\mu_Y}$ from $\\mu_Y$ in units of SD ($\\alpha_{\\sigma_Y}$)',
                'Deviation of prior belief $\\alpha_{\\mu_Y}$ from $\\mu_A$ in units of SD ($\\alpha_{\\sigma_A}$)']
    for scan, x_lims in zip(scans, x_lim_arrays):
        for var_name, x_label, mean_of_var, std_of_var, x_lim, y_lim in zip(var_names, x_labels, mean_of_vars, std_of_vars, x_lims, y_lims):
            plot_CATE_for_var(var=var_name, std_of_x=std_of_var,
                              mean_of_x=mean_of_var, x_label=x_label,
                              file_name=file_name, x_lim=x_lim,
                              y_lim=y_lim, scan=scan)


def _compute_grid(mod_var_name, scan_type):
    """
    Return the predefined list of prior values for the given variable
    and scan type. Used to subset results to a legible set of x-positions
    in the boxplot.
    """
    scm_noise_parameters = {'alpha_mu_X': 80, 'alpha_sigma_X': 10,
                            'alpha_mu_A': 2, 'alpha_sigma_A': 1.0,
                            'alpha_mu_Y': 0.0, 'alpha_sigma_Y': 0.1,
                            'N_E': 1.0}
    deviations = range(-30, 31)
    if scan_type == 'wide':
        params = {
            'mu_A':   [scm_noise_parameters['alpha_mu_A'] + d * scm_noise_parameters['alpha_sigma_A'] for d in deviations],
            'mu_X':   [scm_noise_parameters['alpha_mu_X'] + d * scm_noise_parameters['alpha_sigma_X'] for d in deviations],
            'mu_Y':   [scm_noise_parameters['alpha_mu_Y'] + d * scm_noise_parameters['alpha_sigma_Y'] for d in deviations],
            'N_E_mu': [scm_noise_parameters['N_E'] + d * 0.05 for d in deviations],
        }
    elif scan_type == 'focused':
        params = {
            'mu_A':   [scm_noise_parameters['alpha_mu_A'] + d / 10 * scm_noise_parameters['alpha_sigma_A'] for d in deviations],
            'mu_X':   [scm_noise_parameters['alpha_mu_X'] + d / 10 * scm_noise_parameters['alpha_sigma_X'] for d in deviations],
            'mu_Y':   [scm_noise_parameters['alpha_mu_Y'] + d / 10 * scm_noise_parameters['alpha_sigma_Y'] for d in deviations],
            'N_E_mu': [scm_noise_parameters['N_E'] + d / 10 * 0.05 for d in deviations],
        }
    return params[mod_var_name]


def match_to_grid(df, mod_var_name, scan_type):
    """
    Subset a results DataFrame to rows whose modified-prior value falls
    on the predefined grid for the given scan type. Needed for the
    boxplot, which treats the x-axis as categorical.

    Args:
        df (pd.DataFrame): Results for one modified prior (from load_results).
        mod_var_name (str): Name of the modified prior (e.g. 'mu_X').
        scan_type (str): 'wide' or 'focused'.

    Returns:
        pd.DataFrame: Filtered copy of df.
    """
    grid = _compute_grid(mod_var_name, scan_type)
    return df[df['New value of modified prior'].isin(grid)].copy()


def _select_display_values(df, param_col, max_boxes):
    """Pick up to max_boxes evenly-spaced unique x-values from df."""
    unique_vals = sorted(df[param_col].unique())
    step = max(1, len(unique_vals) // max_boxes)
    return unique_vals[::step]


def _box_style(color):
    """Consistent matplotlib boxplot style for one series."""
    return dict(
        patch_artist=True,
        medianprops=dict(color='black', linewidth=1.5),
        boxprops=dict(facecolor=color, alpha=0.7),
        whiskerprops=dict(color=color),
        capprops=dict(color=color),
        flierprops=dict(marker='o', markerfacecolor=color, markersize=3, alpha=0.5),
    )


def _draw_cate_panel(ax, df, param_col, colors, threshold,
                     y_lim_cate=None):
    """Draw the CATE line plot onto ax. Returns x_all (sorted unique x values)."""
    cate_fields = [
        ('Prior CATE (sample mean)',
         'Prior CATE Standard Deviation (sample estimate)'),
        ('Posterior CATE (sample mean)',
         'Posterior CATE Standard Deviation (sample estimate)'),
    ]
    cate_labels = ['Without ML-DS', 'With ML-DS']
    summaries = [
        _mixture_moments(df, param_col, mean_col, std_col)
        for mean_col, std_col in cate_fields
    ]
    x_all = summaries[0].index.values
    y_post = yerr_post = None

    for i, ((mean_col, _std_col), summary, label) in enumerate(
            zip(cate_fields, summaries, cate_labels)):
        y = summary['mean'].values
        yerr = summary['std'].values
        ax.plot(x_all, y, color=colors[i], label=label)
        ax.fill_between(x_all, y - yerr, y + yerr, alpha=0.2, color=colors[i])
        if mean_col == 'Posterior CATE (sample mean)':
            y_post, yerr_post = y, yerr

    true_cate_mean = df['True CATE (sample mean)'].mean()
    ax.axhline(y=true_cate_mean, color='black', linestyle=(0, (8, 12)), label='True value')

    if y_post is not None:
        mask = (true_cate_mean > y_post - yerr_post) & (true_cate_mean < y_post + yerr_post)
        ax.fill_between(x_all, 0, 1, where=mask,
                        transform=ax.get_xaxis_transform(),
                        color='lightgray', alpha=0.4)
    ax.axhline(y=threshold, linestyle='--', color='black', label='Treatment threshold')
    if y_lim_cate is not None:
        ax.set_ylim(y_lim_cate)
    return x_all


def _draw_outcome_panel(ax, df, param_col, x_all, colors):
    """Draw the E[Y|do(A)] line plot onto ax."""
    treatments = {}
    for key, column in (('A0', 'A0_treatment'), ('A1', 'A1_treatment')):
        values = pd.to_numeric(df[column], errors='coerce')
        unique_values = values[np.isfinite(values)].unique()
        if len(unique_values) != 1 or len(unique_values) != len(values.unique()):
            raise ValueError(
                '{} must contain one finite treatment value'.format(column))
        treatments[key] = '{:g}'.format(unique_values[0])
    outcome_series = [
        ('expected_prior_outcome_A0_mean', 'expected_prior_outcome_A0_std',
         colors[0], '-', 'Without ML-DS (A={})'.format(treatments['A0'])),
        ('expected_posterior_outcome_A0_mean', 'expected_posterior_outcome_A0_std',
         colors[1], '-', 'With ML-DS (A={})'.format(treatments['A0'])),
        ('expected_prior_outcome_A1_mean', 'expected_prior_outcome_A1_std',
         colors[0], '--', 'Without ML-DS (A={})'.format(treatments['A1'])),
        ('expected_posterior_outcome_A1_mean', 'expected_posterior_outcome_A1_std',
         colors[1], '--', 'With ML-DS (A={})'.format(treatments['A1'])),
    ]
    for mean_col, std_col, color, ls, label in outcome_series:
        summary = _mixture_moments(df, param_col, mean_col, std_col)
        y = summary['mean'].values
        yerr = summary['std'].values
        ax.plot(x_all, y, color=color, linestyle=ls, label=label)
        ax.fill_between(x_all, y - yerr, y + yerr, alpha=0.2, color=color)
    true_a0_mean = df['potential_outcome_A0_mean'].mean()
    true_a1_mean = df['potential_outcome_A1_mean'].mean()
    ax.axhline(
        y=true_a0_mean, color='black', linestyle=(0, (8, 12)),
        label='True value (A={})'.format(treatments['A0']))
    ax.axhline(
        y=true_a1_mean, color='black', linestyle=(0, (4, 6)),
        label='True value (A={})'.format(treatments['A1']))


def _draw_boxplot_panel(ax, df, param_col, max_boxes, prior_color, posterior_color,
                        x_lim=None, max_labels=10):
    """Draw the Y outcome boxplot onto ax."""
    display_vals = _select_display_values(df, param_col, max_boxes)
    df_box = df[df[param_col].isin(display_vals)]
    step = display_vals[1] - display_vals[0] if len(display_vals) > 1 else 1.0
    offset = step * 0.2
    width = step * 0.3
    prior_data = [df_box[df_box[param_col] == v]['Y_mean_prior_treatment'].values
                  for v in display_vals]
    posterior_data = [df_box[df_box[param_col] == v]['Y_mean_posterior_treatment'].values
                      for v in display_vals]
    ax.boxplot(prior_data,
               positions=[v - offset for v in display_vals],
               widths=width, **_box_style(prior_color))
    ax.boxplot(posterior_data,
               positions=[v + offset for v in display_vals],
               widths=width, **_box_style(posterior_color))
    if x_lim is not None:
        ax.set_xlim(x_lim)
        midpoint = (x_lim[0] + x_lim[1]) / 2.0
    else:
        midpoint = (display_vals[0] + display_vals[-1]) / 2.0
    n = len(display_vals)
    midpoint_idx = min(range(n), key=lambda i: abs(display_vals[i] - midpoint))
    n_labels = min(max_labels, n)
    if n_labels <= 1:
        visible = {midpoint_idx}
    else:
        # Evenly spaced label indices across the full range, then snap
        # whichever one lands nearest the midpoint onto it exactly - the
        # "aligned"/zero-misalignment reference must stay labeled, and
        # nudging rather than adding it avoids two labels crowding together.
        stride_indices = [round(i * (n - 1) / (n_labels - 1))
                          for i in range(n_labels)]
        closest = min(range(n_labels),
                      key=lambda j: abs(stride_indices[j] - midpoint_idx))
        stride_indices[closest] = midpoint_idx
        visible = set(stride_indices)
    ax.set_xticks(display_vals)
    ax.set_xticklabels(
        ['{:.3g}'.format(v) if i in visible else ''
         for i, v in enumerate(display_vals)],
        rotation=0, ha='center')


def plot_combined_for_var(df, variable_name, mean_x, std_x, x_label,
                          x_lim=None, y_lim_cate=None, max_boxes=30,
                          threshold=5, scan=''):
    """
    Combined CATE line plot (top), E[Y|do(A)] line plot (middle), and Y outcome
    boxplot (bottom) with a shared continuous x-axis.

    Args:
        df (pd.DataFrame): Results for one modified prior (from load_results).
        variable_name (str): Name of the modified prior, used in the output
            file name.
        mean_x (float): Center of the x-axis (for normalization). Pass None
            to skip normalization.
        std_x (float): Scale of the x-axis (for normalization). Pass None
            to skip normalization.
        x_label (str): Label for the shared x-axis.
        x_lim ((float, float)): Horizontal axis limits after normalization.
        y_lim_cate ((float, float)): Vertical axis limits for the CATE panel.
        max_boxes (int): Maximum number of x-positions in the boxplot.
        threshold (float): CATE threshold line drawn in the CATE panel.
        scan (str): Scan label used in the output file name.

    Notes:
        The uncertainty bands are empirical-mixture standard deviations,
        combining the stored within-patient variance with variation between
        observed patients.
    """
    param_col = 'New value of modified prior'
    df = df.copy()
    if std_x is not None:
        df[param_col] = (df[param_col] - mean_x) / std_x

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    prior_color, posterior_color = colors[0], colors[1]

    if x_lim is not None:
        effective_xlim = x_lim
    else:
        x_min = df[param_col].min()
        x_max = df[param_col].max()
        margin = (x_max - x_min) * 0.03
        effective_xlim = (x_min - margin, x_max + margin)

    fig, (ax_top, ax_mid, ax_bot) = plt.subplots(
        3, 1, sharex=True, figsize=(12, 11),
        gridspec_kw={'height_ratios': [1, 1, 1]})
    fig.subplots_adjust(hspace=0.05)

    x_all = _draw_cate_panel(
        ax_mid, df, param_col, colors, threshold, y_lim_cate)
    ax_mid.set_ylabel('CATE')
    ax_mid.legend(loc='best')

    _draw_outcome_panel(ax_top, df, param_col, x_all, colors)
    ax_top.set_ylabel('E[Y | do(A)]')
    ax_top.legend(loc='best')

    _draw_boxplot_panel(ax_bot, df, param_col, max_boxes, prior_color,
                        posterior_color, effective_xlim)
    ax_bot.legend(handles=[
        mpatches.Patch(facecolor=prior_color, alpha=0.7, label='Without ML-DS'),
        mpatches.Patch(facecolor=posterior_color, alpha=0.7, label='With ML-DS'),
    ])
    ax_bot.set_ylabel('Y outcome')
    ax_bot.set_xlabel(x_label)

    # Set xlim once; sharex=True propagates it to the other two panels.
    ax_top.set_xlim(effective_xlim)

    plt.savefig('./fig/{}_{}_combined.pdf'.format(scan, variable_name),
                bbox_inches='tight')
    plt.clf()


def plot_combined_grid(file_name='./results/results_18_2.csv', scan='wide',
                       threshold=5, max_boxes=30, scan_centers=None,
                       scan_deviations=None):
    """
    Create a 2×3 grid figure for mu_X, mu_A, and N_E.

    Columns correspond to the three variables; rows correspond to the CATE
    panel and the Y outcome boxplot. Each row shares a common y-axis scale
    across all three variable columns.

    Args:
        file_name (str): Path to the results CSV file.
        scan (str): 'wide' or 'focused'; selects x-axis limits.
        threshold (float): CATE threshold line value.
        max_boxes (int): Maximum number of x-positions in the boxplot.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)``. The historical no-intercept values are used
            when omitted.
        scan_deviations (sequence or None): Optional scan offsets used for
            x-axis limits.
    """
    var_names  = ['mu_X', 'mu_A', 'N_E_mu']
    historical_centers = {
        'mu_X': (80.0, 10.0),
        'mu_A': (2.0, 1.0),
        'N_E_mu': (1.0, 0.05),
    }
    centers = historical_centers if scan_centers is None else {
        **historical_centers, **scan_centers}
    # N_E is shown on its original scale; the remaining prior means are
    # normalized to registered scan units.
    mean_of_vars = [
        None if var == 'N_E_mu' else centers[var][0]
        for var in var_names
    ]
    std_of_vars = [
        None if var == 'N_E_mu' else centers[var][1]
        for var in var_names
    ]
    x_lims_by_scan = {
        'wide':    [(-30, 30), (-30, 30), (-0.5, 2.5)],
        'focused': [(-3, 3),   (-3, 3),   None],
    }
    col_titles = [
        r'$\alpha_{\mu_X}$',
        r'$\alpha_{\mu_A}$',
        r'$N_E$',
    ]
    x_labels = [
        r'Deviation of $\alpha_{\mu_X}$ from $\mu_X$ in units of SD',
        r'Deviation of $\alpha_{\mu_A}$ from $\mu_A$ in units of SD',
        r'Prior belief on $N_E$',
    ]

    if scan_deviations is None:
        x_lims = x_lims_by_scan.get(scan, x_lims_by_scan['wide'])
    else:
        lower, upper = min(scan_deviations), max(scan_deviations)
        n_e_center, n_e_step = centers['N_E_mu']
        x_lims = [
            (lower, upper),
            (lower, upper),
            (n_e_center + lower * n_e_step,
             n_e_center + upper * n_e_step),
        ]
    param_col = 'New value of modified prior'
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    prior_color, posterior_color = colors[0], colors[1]

    results = load_results(file_name)

    fig, axes = plt.subplots(2, 3, sharex='col', sharey='row', figsize=(16, 7.5))
    fig.subplots_adjust(hspace=0.05, wspace=0.05)

    for col, (var, mean_x, std_x, x_lim, col_title, x_label) in enumerate(
            zip(var_names, mean_of_vars, std_of_vars,
                x_lims, col_titles, x_labels)):
        df = results[var].copy()
        if std_x is not None:
            df[param_col] = (df[param_col] - mean_x) / std_x

        ax_cate = axes[0, col]
        ax_bot  = axes[1, col]
        show_legend = (col == 2)

        if x_lim is not None:
            effective_xlim = x_lim
        else:
            x_min = df[param_col].min()
            x_max = df[param_col].max()
            margin = (x_max - x_min) * 0.03
            effective_xlim = (x_min - margin, x_max + margin)

        _draw_cate_panel(ax_cate, df, param_col, colors, threshold)
        ax_cate.set_title(col_title)
        if show_legend:
            ax_cate.legend(loc='best', fontsize='small')

        _draw_boxplot_panel(ax_bot, df, param_col, max_boxes,
                            prior_color, posterior_color, effective_xlim)
        if show_legend:
            ax_bot.legend(handles=[
                mpatches.Patch(facecolor=prior_color,     alpha=0.7, label='Without ML-DS'),
                mpatches.Patch(facecolor=posterior_color, alpha=0.7, label='With ML-DS'),
            ], fontsize='small')
        ax_bot.set_xlabel(x_label)

        # Set xlim once; sharex='col' propagates it to the other panel.
        ax_cate.set_xlim(effective_xlim)

    axes[0, 0].set_ylabel('CATE')
    axes[1, 0].set_ylabel('Y outcome')

    plt.savefig('./fig/{}_grid_combined.pdf'.format(scan), bbox_inches='tight')
    plt.clf()


def plot_intercept_comparison_grid(
        no_intercept_file, intercept_file, mean_x=80.0, std_x=10.0,
        threshold=5, max_boxes=30, x_lim=None,
        x_label=r'Deviation of $\alpha_{X\mu}$ from $\mu_X$ in units of SD',
        font_scale=1.0, legend_font_scale=None, max_labels=10, wspace=0.05,
        n_y_ticks=None, output_name='mu_x_intercept_comparison'):
    """
    2x2 grid comparing the mu_X scan across two fixed-coefficient designs.

    Columns: no-intercept (left) vs. intercept (right) prediction model.
    Rows: the CATE panel and the Y outcome boxplot, same as
    :func:`plot_combined_grid`. Both columns share y-axis scales per row.

    Args:
        no_intercept_file (str): Results CSV for the no-intercept design.
        intercept_file (str): Results CSV for the intercept design.
        mean_x (float): Mean of X used to normalize the x-axis.
        std_x (float): Standard deviation of X used to normalize the x-axis.
        threshold (float): CATE threshold line value.
        max_boxes (int): Maximum number of x-positions in the boxplot.
        x_lim ((float, float) or None): Shared x-axis limits after
            normalization. Computed from the data when omitted.
        x_label (str): Shared x-axis label.
        font_scale (float): Multiplier on the default font size for every
            text element (title, axis labels/ticks, legend). See
            :func:`plot_cate_boxplot_grid` for the rationale.
        legend_font_scale (float or None): Multiplier on the *original*
            (unscaled) font size used for the legend text specifically,
            overriding ``font_scale`` for just the legend. ``None``
            keeps the legend scaling with everything else.
        max_labels (int): Maximum number of visible numeric tick labels
            on the boxplot row's x-axis. The midpoint of each column's
            axis range always gets a label even if the regular stride
            skips it.
        wspace (float): Horizontal gap between the two columns, as a
            fraction of the average panel width.
        n_y_ticks (int or None): Target number of y-axis ticks on the
            CATE row. ``None`` keeps the default auto locator.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    param_col = 'New value of modified prior'
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    prior_color, posterior_color = colors[0], colors[1]

    sources = [
        ('No intercept', no_intercept_file),
        ('Intercept', intercept_file),
    ]

    base_font_size = plt.rcParams['font.size']
    legend_fontsize = (
        'small' if legend_font_scale is None
        else base_font_size * legend_font_scale)

    with plt.rc_context({'font.size': base_font_size * font_scale}):
        fig, axes = plt.subplots(2, 2, sharex='col', sharey='row', figsize=(11, 7.5))
        fig.subplots_adjust(hspace=0.05, wspace=wspace)

        for col, (col_title, file_name) in enumerate(sources):
            df = load_results(file_name)['mu_X'].copy()
            df[param_col] = (df[param_col] - mean_x) / std_x

            ax_cate = axes[0, col]
            ax_bot  = axes[1, col]
            show_legend = (col == 1)

            if x_lim is not None:
                effective_xlim = x_lim
            else:
                x_min = df[param_col].min()
                x_max = df[param_col].max()
                margin = (x_max - x_min) * 0.03
                effective_xlim = (x_min - margin, x_max + margin)

            _draw_cate_panel(ax_cate, df, param_col, colors, threshold)
            ax_cate.set_title(col_title)
            if n_y_ticks is not None:
                ax_cate.yaxis.set_major_locator(
                    MaxNLocator(nbins=n_y_ticks - 1, min_n_ticks=n_y_ticks))
            if show_legend:
                ax_cate.legend(loc='best', fontsize=legend_fontsize)

            _draw_boxplot_panel(ax_bot, df, param_col, max_boxes,
                                prior_color, posterior_color, effective_xlim,
                                max_labels=max_labels)
            if show_legend:
                ax_bot.legend(handles=[
                    mpatches.Patch(facecolor=prior_color,     alpha=0.7, label='Without ML-DS'),
                    mpatches.Patch(facecolor=posterior_color, alpha=0.7, label='With ML-DS'),
                ], fontsize=legend_fontsize)
            ax_bot.set_xlabel(x_label)

            # Set xlim once; sharex='col' propagates it to the other panel.
            ax_cate.set_xlim(effective_xlim)

        axes[0, 0].set_ylabel('Belief of CATE')
        axes[1, 0].set_ylabel('True outcome Y')
        fig.align_ylabels(axes[:, 0])

    plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
    plt.clf()


# Per-panel size used by plot_combined_grid's 2x3 layout (figsize=(16, 7.5)),
# reused so grids with a different column count keep the same proportions.
_CATE_BOXPLOT_PANEL_SIZE = (16 / 3, 7.5 / 2)

# Math-mode display labels for the scanned priors, used in place of the
# raw column/row names (which stay as-is for data lookups).
_PRIOR_DISPLAY_LABELS = {
    'mu_A':   r'$\alpha_{\mu_A}$',
    'mu_X':   r'$\alpha_{\mu_X}$',
    'mu_Y':   r'$\alpha_{\mu_Y}$',
    'N_E_mu': r'$N_E$',
}


def _broadcast_per_column(value, n_cols, name):
    """Return a length-n_cols list: value repeated, or value itself if
    already a sequence of that length (per-column override)."""
    if isinstance(value, (list, tuple)) and len(value) == n_cols:
        return list(value)
    if isinstance(value, (list, tuple)):
        raise ValueError(
            '{} has length {}, expected 1 (broadcast) or {} (per column)'
            .format(name, len(value), n_cols))
    return [value] * n_cols


def plot_cate_boxplot_grid(
        columns, mean_x, std_x, x_label, threshold=5, max_boxes=30,
        x_lim=None, font_scale=1.0, legend_font_scale=None, max_labels=10,
        wspace=0.05, n_y_ticks=None, output_name='grid'):
    """
    General 2-row (CATE, Y outcome boxplot) grid with one column per entry
    in ``columns``. Panels use :data:`_CATE_BOXPLOT_PANEL_SIZE` so grids
    with fewer or more columns than :func:`plot_combined_grid`'s 2x3 layout
    keep the same per-panel aspect ratio.

    Args:
        columns (sequence of (str, pandas.DataFrame)): One (title, df) pair
            per column. Each df should already be filtered to a single
            modified prior (e.g. via ``load_results(file_name)['mu_X']``).
        mean_x (float or sequence of float): Mean used to normalize the
            x-axis. A single value is used for every column; a sequence
            must have one entry per column (e.g. different priors have
            different centers).
        std_x (float or sequence of float): Standard deviation used to
            normalize the x-axis, same broadcast rule as ``mean_x``.
        x_label (str or sequence of str): x-axis label, same broadcast
            rule as ``mean_x``.
        threshold (float): CATE threshold line value.
        max_boxes (int): Maximum number of x-positions in the boxplot.
        x_lim ((float, float), None, or list thereof): Axis limits after
            normalization. A single value (or None, for auto) applies to
            every column; a list with one entry per column allows mixing
            explicit and auto-computed limits (None for a given entry
            computes that column's limits from its data).
        font_scale (float): Multiplier on the default font size for every
            text element (title, axis labels/ticks, legend). The figure
            size itself (:data:`_CATE_BOXPLOT_PANEL_SIZE`) doesn't change,
            so values above 1 are meant for figures that will be shrunk
            a lot when placed in a paper (e.g. a multi-column grid on an
            A4 page).
        legend_font_scale (float or None): Multiplier on the *original*
            (unscaled) font size used for the legend text specifically,
            overriding ``font_scale`` for just the legend. Useful when
            ``font_scale`` is pushed high enough that the legend box
            would otherwise overflow the panel. ``None`` (default) keeps
            the legend scaling with everything else via ``font_scale``.
        max_labels (int): Maximum number of visible numeric tick labels
            on the boxplot row's x-axis (the tick marks themselves still
            show one per box). The midpoint of each column's axis range
            always gets a label even if the regular stride skips it.
        wspace (float): Horizontal gap between columns, as a fraction of
            the average panel width (matplotlib's ``subplots_adjust``
            convention). Larger values keep adjacent columns' edge tick
            labels from crowding each other.
        n_y_ticks (int or None): Target number of y-axis ticks on the
            CATE row (matplotlib's auto locator otherwise picks however
            many it judges fit, e.g. just 3 for a wide range). ``None``
            keeps the default auto locator.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    param_col = 'New value of modified prior'
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    prior_color, posterior_color = colors[0], colors[1]
    n_cols = len(columns)
    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    mean_x_per_col = _broadcast_per_column(mean_x, n_cols, 'mean_x')
    std_x_per_col = _broadcast_per_column(std_x, n_cols, 'std_x')
    x_label_per_col = _broadcast_per_column(x_label, n_cols, 'x_label')
    base_font_size = plt.rcParams['font.size']
    legend_fontsize = (
        'small' if legend_font_scale is None
        else base_font_size * legend_font_scale)

    with plt.rc_context({'font.size': base_font_size * font_scale}):
        fig, axes = plt.subplots(
            2, n_cols, sharex='col', sharey='row',
            figsize=(panel_width * n_cols, panel_height * 2), squeeze=False)
        fig.subplots_adjust(hspace=0.05, wspace=wspace)

        # x_lim may be a single (min, max)/None applied to every column, or
        # a list with one (min, max)/None entry per column (None -> auto
        # for that column specifically, e.g. a raw-scale column next to
        # normalized ones).
        if isinstance(x_lim, list) and len(x_lim) == n_cols:
            x_lim_per_col = x_lim
        else:
            x_lim_per_col = [x_lim] * n_cols

        for col, (col_title, df) in enumerate(columns):
            df = df.copy()
            df[param_col] = (
                df[param_col] - mean_x_per_col[col]) / std_x_per_col[col]

            ax_cate = axes[0, col]
            ax_bot  = axes[1, col]
            show_legend = (col == n_cols - 1)

            if x_lim_per_col[col] is not None:
                effective_xlim = x_lim_per_col[col]
            else:
                x_min = df[param_col].min()
                x_max = df[param_col].max()
                margin = (x_max - x_min) * 0.03
                effective_xlim = (x_min - margin, x_max + margin)

            _draw_cate_panel(ax_cate, df, param_col, colors, threshold)
            ax_cate.set_title(col_title)
            if n_y_ticks is not None:
                ax_cate.yaxis.set_major_locator(
                    MaxNLocator(nbins=n_y_ticks - 1, min_n_ticks=n_y_ticks))
            if show_legend:
                ax_cate.legend(loc='best', fontsize=legend_fontsize)

            _draw_boxplot_panel(ax_bot, df, param_col, max_boxes,
                                prior_color, posterior_color, effective_xlim,
                                max_labels=max_labels)
            if show_legend:
                ax_bot.legend(handles=[
                    mpatches.Patch(facecolor=prior_color,     alpha=0.7, label='Without ML-DS'),
                    mpatches.Patch(facecolor=posterior_color, alpha=0.7, label='With ML-DS'),
                ], fontsize=legend_fontsize)
            ax_bot.set_xlabel(x_label_per_col[col])

            # Set xlim once; sharex='col' propagates it to the other panel.
            ax_cate.set_xlim(effective_xlim)

        axes[0, 0].set_ylabel('Belief of CATE')
        axes[1, 0].set_ylabel('True outcome Y')
        fig.align_ylabels(axes[:, 0])

        plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
        plt.clf()


def plot_cate_boxplot_stacked_grid(
        blocks, threshold=5, max_boxes=30, block_gap=0.15,
        output_name='stacked_grid'):
    """
    Stack multiple :func:`plot_cate_boxplot_grid`-style 2-row blocks
    vertically into one figure - e.g. two 2-column blocks (CATE +
    boxplot rows each) stacked to give a 4x2 figure, as if two 2x2 grids
    were placed one above the other. All blocks must have the same
    number of columns; each column's x-axis is independent per block
    (row-sharing works like :func:`plot_cate_boxplot_grid`: within each
    block's own CATE/boxplot row pair, not across blocks, since a given
    column index can hold a different variable per block).

    Uses a nested GridSpec so the gap between blocks (``block_gap``) can
    be larger than the tight gap within a block's own CATE/boxplot pair
    (fixed at 0.05, matching :func:`plot_cate_boxplot_grid`) - otherwise
    axis tick labels and titles from adjacent blocks collide.

    Args:
        blocks (sequence of dict): One entry per block, stacked top to
            bottom. Each dict takes the same keys as
            :func:`plot_cate_boxplot_grid`'s arguments: ``columns``
            (sequence of ``(title, df)``), ``mean_x``, ``std_x``,
            ``x_label`` (each a single value or one per column), and
            optionally ``x_lim`` (single value, None, or one per column).
        threshold (float): CATE threshold line value.
        max_boxes (int): Maximum number of x-positions in the boxplot.
        block_gap (float): GridSpec ``hspace`` between blocks (as a
            fraction of panel height). Larger than the within-block gap
            so cross-block axis labels/titles have room.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    param_col = 'New value of modified prior'
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    prior_color, posterior_color = colors[0], colors[1]
    n_blocks = len(blocks)
    n_cols = len(blocks[0]['columns'])
    if any(len(block['columns']) != n_cols for block in blocks):
        raise ValueError('every block must have the same number of columns')
    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    nrows = 2 * n_blocks

    fig = plt.figure(figsize=(panel_width * n_cols, panel_height * nrows))
    outer_gs = fig.add_gridspec(n_blocks, 1, hspace=block_gap)
    axes = np.empty((nrows, n_cols), dtype=object)
    for b in range(n_blocks):
        inner_gs = outer_gs[b].subgridspec(2, n_cols, hspace=0.05, wspace=0.05)
        for r in range(2):
            for c in range(n_cols):
                axes[2 * b + r, c] = fig.add_subplot(
                    inner_gs[r, c],
                    sharex=axes[2 * b, c] if r == 1 else None,
                    sharey=axes[2 * b + r, 0] if c > 0 else None)

    for b, block in enumerate(blocks):
        columns = block['columns']
        mean_x_per_col = _broadcast_per_column(block['mean_x'], n_cols, 'mean_x')
        std_x_per_col = _broadcast_per_column(block['std_x'], n_cols, 'std_x')
        x_label_per_col = _broadcast_per_column(block['x_label'], n_cols, 'x_label')
        x_lim = block.get('x_lim')
        if isinstance(x_lim, list) and len(x_lim) == n_cols:
            x_lim_per_col = x_lim
        else:
            x_lim_per_col = [x_lim] * n_cols

        row_cate, row_bot = 2 * b, 2 * b + 1

        for col, (col_title, df) in enumerate(columns):
            df = df.copy()
            df[param_col] = (df[param_col] - mean_x_per_col[col]) / std_x_per_col[col]

            ax_cate = axes[row_cate, col]
            ax_bot  = axes[row_bot, col]
            show_legend = (b == 0 and col == n_cols - 1)

            if col > 0:
                # Same add_subplot(sharey=...) caveat as sharex: the range
                # is linked, but interior tick labels aren't hidden on
                # their own.
                plt.setp(ax_cate.get_yticklabels(), visible=False)
                plt.setp(ax_bot.get_yticklabels(), visible=False)

            if x_lim_per_col[col] is not None:
                effective_xlim = x_lim_per_col[col]
            else:
                x_min = df[param_col].min()
                x_max = df[param_col].max()
                margin = (x_max - x_min) * 0.03
                effective_xlim = (x_min - margin, x_max + margin)

            _draw_cate_panel(ax_cate, df, param_col, colors, threshold)
            ax_cate.set_title(col_title)
            if show_legend:
                ax_cate.legend(loc='best', fontsize='small')

            _draw_boxplot_panel(ax_bot, df, param_col, max_boxes,
                                prior_color, posterior_color, effective_xlim)
            if show_legend:
                ax_bot.legend(handles=[
                    mpatches.Patch(facecolor=prior_color,     alpha=0.7, label='Without ML-DS'),
                    mpatches.Patch(facecolor=posterior_color, alpha=0.7, label='With ML-DS'),
                ], fontsize='small')
            ax_bot.set_xlabel(x_label_per_col[col])

            # Set xlim once; sharex (set above) propagates it to ax_bot.
            ax_cate.set_xlim(effective_xlim)
            # add_subplot(sharex=...) links the range but, unlike
            # plt.subplots(sharex=...), doesn't hide interior tick labels
            # on its own - do it explicitly so the shared scale reads
            # clearly instead of showing duplicate tick labels.
            plt.setp(ax_cate.get_xticklabels(), visible=False)

        axes[row_cate, 0].set_ylabel('CATE')
        axes[row_bot, 0].set_ylabel('Y outcome')

    plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
    plt.clf()


def plot_all_combined(file_name='./results/results_18_2.csv', scan='wide',
                      scan_centers=None, scan_deviations=None):
    """
    Create combined figures for all modified priors for one scan type.

    Args:
        file_name (str): Path and name of result file.
        scan (str): 'wide' (default) or 'focused'.
    """
    var_names = ['mu_X', 'N_E_mu', 'mu_Y', 'mu_A']
    historical_centers = {
        'mu_X': (80.0, 10.0),
        'N_E_mu': (1.0, 0.05),
        'mu_Y': (0.0, 0.1),
        'mu_A': (2.0, 1.0),
    }
    centers = historical_centers if scan_centers is None else {
        **historical_centers, **scan_centers}
    mean_of_vars = [
        None if var == 'N_E_mu' else centers[var][0]
        for var in var_names
    ]
    std_of_vars = [
        None if var == 'N_E_mu' else centers[var][1]
        for var in var_names
    ]
    x_lims_by_scan = {
        'wide':    [(-30, 30), (-0.5, 2.5), (-30, 30), (-30, 30)],
        'focused': [(-3, 3),   None,  (-3, 3),   (-3, 3)],
    }
    y_lim_cates = [(None, None), (-30, 50), (-15, 35), (None, None)]
    x_labels = [
        r'Deviation of prior belief $\alpha_{\mu_X}$ from $\mu_X$ in units of SD ($\alpha_{\sigma_X}$)',
        r'Prior belief on $N_E$',
        r'Deviation of prior belief $\alpha_{\mu_Y}$ from $\mu_Y$ in units of SD ($\alpha_{\sigma_Y}$)',
        r'Deviation of prior belief $\alpha_{\mu_A}$ from $\mu_A$ in units of SD ($\alpha_{\sigma_A}$)',
    ]

    if scan_deviations is None:
        x_lims = x_lims_by_scan.get(scan, x_lims_by_scan['wide'])
    else:
        lower, upper = min(scan_deviations), max(scan_deviations)
        x_lims = [
            (lower, upper),
            (centers['N_E_mu'][0] + lower * centers['N_E_mu'][1],
             centers['N_E_mu'][0] + upper * centers['N_E_mu'][1]),
            (lower, upper),
            (lower, upper),
        ]
    results = load_results(file_name)
    for var, mean_x, std_x, x_lim, y_lim_cate, x_label in zip(
            var_names, mean_of_vars, std_of_vars,
            x_lims, y_lim_cates, x_labels):
        plot_combined_for_var(
            df=results[var],
            variable_name=var,
            mean_x=mean_x,
            std_x=std_x,
            x_label=x_label,
            x_lim=x_lim,
            y_lim_cate=y_lim_cate if y_lim_cate != (None, None) else None,
            scan=scan,
        )


def plot_cate_change_for_var(df, variable_name, mean_x, std_x, x_label,
                             scan='', misalignment_sds=(-5, 0, 5)):
    """
    Plot ΔCATE (posterior − prior) vs X_o for three levels of prior misalignment.

    Selects the rows whose "New value of modified prior" is closest to
    mean_x + sd * std_x for each sd in misalignment_sds (~50 rows per level,
    covering the range of X_o values).

    Args:
        df (pd.DataFrame): Results for one modified prior (from load_results).
        variable_name (str): Name of the modified prior.
        mean_x (float): True (aligned) value of the prior parameter.
        std_x (float): 1 SD unit for this parameter.
        x_label (str): X-axis label.
        scan (str): Label used in the output file name.
        misalignment_sds (tuple): SD offsets to plot (default −1, 0, +1).
    """
    param_col = 'New value of modified prior'
    available_vals = sorted(df[param_col].unique())

    sd_labels = {-5: r'$-5$ SD', 0: 'Aligned', 5: r'$+5$ SD'}
    selected = {
        sd: min(available_vals, key=lambda v: abs(v - (mean_x + sd * std_x)))
        for sd in misalignment_sds
    }

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 8),
        gridspec_kw={'height_ratios': [1, 1]})
    fig.subplots_adjust(hspace=0.05)

    for i, sd in enumerate(misalignment_sds):
        val = selected[sd]
        subset = df[df[param_col] == val].sort_values('X_o')
        x = subset['X_o'].values
        prior_cate = subset['Prior CATE (sample mean)'].values
        post_cate = subset['Posterior CATE (sample mean)'].values
        color = colors[i]
        label = sd_labels.get(sd, '{:+d} SD'.format(sd))

        ax_top.plot(x, post_cate - prior_cate, color=color, label=label)
        ax_bot.plot(x, post_cate,  color=color, linestyle='-',
                    label='Posterior ({})'.format(label))
        ax_bot.plot(x, prior_cate, color=color, linestyle='--',
                    label='Prior ({})'.format(label))

    ax_top.axhline(y=0, color='black', linestyle=':', linewidth=0.8)
    ax_top.set_ylabel('Posterior CATE − Prior CATE')
    ax_top.legend(loc='best')

    ax_bot.set_ylabel('CATE')
    ax_bot.set_xlabel(x_label)
    ax_bot.legend(loc='best')

    plt.savefig('./fig/{}_{}_cate_change.pdf'.format(scan, variable_name),
                bbox_inches='tight')
    plt.clf()


def plot_all_cate_change(file_name='./results/results.csv', scan=''):
    """
    Create ΔCATE vs X_o plots for all modified prior variables.

    Args:
        file_name (str): Path to the results CSV file.
        scan (str): Label used in output file names.
    """
    var_names    = ['mu_X', 'mu_Y', 'mu_A', 'N_E_mu']
    mean_of_vars = [80.0,    0.0,    2.0,   1.0]
    std_of_vars  = [10.0,    0.1,    1.0,   1.0]
    x_labels = [
        r'Observation $X^o$',
        r'Observation $X^o$',
        r'Observation $X^o$',
        r'Observation $X^o$'
    ]

    results = load_results(file_name)
    for var, mean_x, std_x, x_label in zip(
            var_names, mean_of_vars, std_of_vars, x_labels):
        plot_cate_change_for_var(
            df=results[var],
            variable_name=var,
            mean_x=mean_x,
            std_x=std_x,
            x_label=x_label,
            scan=scan,
        )


def plot_all(file_name='./results/results_18_2.csv'):
    """
    Create all plots from the results file: separate CATE line plots,
    separate Y boxplots, and combined figures.

    Args:
        file_name (str): Path and name of result file.
    """
    print("Creating plots. Existing files are overwritten.")
    # plot_CATEs(file_name)
    # plot_all_Y(file_name)
    # Plot 3x1 graphs with E(Y|do(A)), CATE, and outcomes for every variable in the data:
    plot_all_combined(file_name)
    # Plot 3x3 graph with all of the above for X, A, N_E to include in paper.
    plot_combined_grid(file_name, scan='wide')
    # Plot effect of X_o on size and magnitude of posterior belief in CATE.
    # Value of X_o seems to have no effect at all, probably due to strong priors.
    plot_all_cate_change()


def _parse_dimensionality(x_o_value):
    parsed = ast.literal_eval(str(x_o_value))
    return len(parsed) if isinstance(parsed, list) else 1


def _to_scan_label(prior_name, value, scan_centers=None):
    centers = SCAN_CENTERS if scan_centers is None else scan_centers
    ref, step = centers.get(prior_name, (0.0, 1.0))
    scan_offset = round((value - ref) / step)
    return '{:+d} units of SD'.format(scan_offset)


_MARKERS_BY_ABS_RANK = ['o', 's', '^', 'D', 'X']


def _line_emphasis(abs_scan_offset, sorted_unique_abs):
    """Return line emphasis by absolute scan-offset rank."""
    rank  = sorted_unique_abs.index(abs_scan_offset)
    n     = max(len(sorted_unique_abs) - 1, 1)
    t     = rank / n                        # 0 = most central, 1 = most extreme
    lw    = 2.5 - 1.8 * t                  # 2.5 → 0.7
    alpha = 1.0 - 0.7 * t                  # 1.0 → 0.3
    return lw, alpha, n - rank


def plot_dimensionality(file_name='./results/results_dimensionality.csv',
                        scan_centers=None):
    """
    Plot mean posterior CATE against covariate dimensionality.

    Args:
        file_name (str): Consolidated dimensionality-results CSV.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)`` used to label scan offsets.
    """
    prior_col   = 'Modified prior'
    value_col   = 'New value of modified prior'
    outcome_col = 'Posterior CATE (sample mean)'
    dim_col     = 'dimensionality'

    df = pd.read_csv(file_name)
    df[dim_col] = df['X_o'].apply(_parse_dimensionality)

    true_cate = df['True CATE (sample mean)'].mean()

    for prior_name, prior_df in df.groupby(prior_col):
        grouped  = prior_df.groupby([dim_col, value_col])
        agg_mean = grouped[outcome_col].mean().unstack(level=value_col)

        dim_values   = sorted(agg_mean.index.tolist())
        prior_values = sorted(agg_mean.columns.tolist())

        centers = SCAN_CENTERS if scan_centers is None else scan_centers
        ref, step = centers.get(prior_name, (0.0, 1.0))
        abs_offsets = sorted({abs(round((v - ref) / step)) for v in prior_values})

        panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
        fig, ax = plt.subplots(figsize=(panel_width, panel_height))
        for pval in prior_values:
            scan_offset = round((pval - ref) / step)
            abs_offset = abs(scan_offset)
            abs_rank = abs_offsets.index(abs_offset)

            color = ('black' if scan_offset == 0 else
                     ('#D6604D' if scan_offset > 0 else '#2166AC'))
            marker = _MARKERS_BY_ABS_RANK[abs_rank % len(_MARKERS_BY_ABS_RANK)]
            lw, alpha, zo = _line_emphasis(abs_offset, abs_offsets)

            y    = agg_mean[pval].values
            ax.plot(dim_values, y,
                    color=color, marker=marker, linewidth=lw,
                    alpha=alpha, zorder=zo,
                    label=_to_scan_label(
                        prior_name, pval, scan_centers=centers))

        ax.axhline(true_cate, color='gray', linewidth=0.8,
                   linestyle=(0, (6, 6)), label='True CATE')

        ax.set_xticks(dim_values)
        ax.set_xticklabels([str(d) for d in dim_values])
        ax.set_xlabel('Number of covariates in X (k)')
        ax.set_ylabel('Posterior CATE (sample mean)')
        ax.set_title('Effect of dimensionality on posterior CATE — {}'.format(prior_name))
        ax.legend(title='Misalignment of prior mean', loc='center left',
                  bbox_to_anchor=(1.02, 0.5), borderaxespad=0)

        plt.savefig('./fig/dim_{}.pdf'.format(prior_name), bbox_inches='tight')
        plt.clf()


def plot_dimensionality_with_priors(
        file_name='./results/results_dimensionality.csv',
        scan_centers=None, prior_name='N_E_mu',
        output_name='dim_N_E_mu_with_priors'):
    """
    Same panel as :func:`plot_dimensionality` for a single prior, but with
    an added dashed line per misalignment value for the Prior CATE
    (solid lines remain the Posterior CATE, keeping
    :func:`plot_dimensionality`'s original red/blue-for-sign scheme). The
    new dashed Prior lines use orange/green for positive/negative
    misalignment instead, so the two are distinguishable by color family
    as well as linestyle. Both keep black for the aligned (0 SD) line.

    Args:
        file_name (str): Consolidated dimensionality-results CSV.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)`` used to label scan offsets.
        prior_name (str): Which scanned prior to plot.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    prior_col = 'Modified prior'
    value_col = 'New value of modified prior'
    dim_col   = 'dimensionality'
    # (outcome column, linestyle, (positive-offset color, negative-offset
    # color)). Posterior keeps plot_dimensionality's original red/blue;
    # prior uses the new orange/green so the two remain distinguishable
    # by color family as well as linestyle.
    cate_fields = [
        ('Prior CATE (sample mean)', '--', ('orange', 'green')),
        ('Posterior CATE (sample mean)', '-', ('#D6604D', '#2166AC')),
    ]

    df = pd.read_csv(file_name)
    df[dim_col] = df['X_o'].apply(_parse_dimensionality)
    true_cate = df['True CATE (sample mean)'].mean()

    this_prior_df = df[df[prior_col] == prior_name]
    grouped = this_prior_df.groupby([dim_col, value_col])

    dim_values = sorted(this_prior_df[dim_col].unique().tolist())
    prior_values = sorted(this_prior_df[value_col].unique().tolist())

    centers = SCAN_CENTERS if scan_centers is None else scan_centers
    ref, step = centers.get(prior_name, (0.0, 1.0))
    abs_offsets = sorted({abs(round((v - ref) / step)) for v in prior_values})

    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    fig, ax = plt.subplots(figsize=(panel_width, panel_height))

    for outcome_col, linestyle, (pos_color, neg_color) in cate_fields:
        agg_mean = grouped[outcome_col].mean().unstack(level=value_col)
        for pval in prior_values:
            scan_offset = round((pval - ref) / step)
            abs_offset = abs(scan_offset)
            abs_rank = abs_offsets.index(abs_offset)

            color = ('black' if scan_offset == 0 else
                     (pos_color if scan_offset > 0 else neg_color))
            marker = _MARKERS_BY_ABS_RANK[abs_rank % len(_MARKERS_BY_ABS_RANK)]
            lw, alpha, zo = _line_emphasis(abs_offset, abs_offsets)

            y = agg_mean[pval].values
            series = 'prior' if linestyle == '--' else 'posterior'
            # N_E_mu's scan "step" (0.05) is just a grid increment, not a
            # genuine standard deviation the way alpha_sigma_X/A/Y are for
            # the other priors - labeling it "units of SD" would be
            # misleading, so show the actual misalignment (pval - ref)
            # instead of the scan-offset multiplier.
            if prior_name == 'N_E_mu':
                label = '{:+g} ({})'.format(pval - ref, series)
            else:
                label = '{} ({})'.format(
                    _to_scan_label(prior_name, pval, scan_centers=centers),
                    series)
            ax.plot(dim_values, y, color=color, marker=marker,
                    linestyle=linestyle, linewidth=lw, alpha=alpha,
                    zorder=zo, label=label)

    ax.axhline(true_cate, color='gray', linewidth=0.8,
               linestyle=(0, (6, 6)), label='True CATE')

    ax.set_xticks(dim_values)
    ax.set_xticklabels([str(d) for d in dim_values])
    ax.set_xlabel('Number of covariates in X (k)')
    ax.set_ylabel('CATE (sample mean)')
    ax.set_title(_PRIOR_DISPLAY_LABELS.get(prior_name, prior_name))
    legend_title = ('Misalignment' if prior_name == 'N_E_mu'
                    else 'Misalignment of prior mean')
    ax.legend(title=legend_title, loc='center left',
              bbox_to_anchor=(1.02, 0.5), borderaxespad=0, fontsize='small')

    plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
    plt.clf()


def plot_joint_posterior_samples(
        x, y, x_label, y_label, title, output_name,
        alpha=0.15, point_size=6, font_scale=1.0):
    """
    Scatter plot of joint posterior samples for two parameters from a
    single agent-model run (e.g. alpha_mu_A and N_E from one
    SinglePredictionCollapsedAgentModel.sample() call - both are
    marginalized during sampling and only available after
    reconstruction, via
    ``agent_model.trace.posterior['<name>'].values.reshape(-1)``).

    Args:
        x, y (array-like): Flattened joint posterior samples, same
            length.
        x_label, y_label (str): Axis labels.
        title (str): Plot title.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
        alpha (float): Point transparency, so density shows through
            overlapping samples.
        point_size (float): Scatter marker size.
        font_scale (float): Multiplier on the default font size for
            every text element (title, axis labels/ticks). See
            :func:`plot_cate_boxplot_grid` for the rationale.
    """
    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    base_font_size = plt.rcParams['font.size']

    with plt.rc_context({'font.size': base_font_size * font_scale}):
        fig, ax = plt.subplots(figsize=(panel_width, panel_height))
        ax.scatter(x, y, s=point_size, alpha=alpha, edgecolors='none')
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(title)

        plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
        plt.clf()


def plot_dimensionality_with_priors_grid(
        file_name='./results/results_dimensionality.csv',
        scan_centers=None,
        var_names=('mu_A', 'N_E_mu', 'mu_X', 'mu_Y'),
        share_y=False, display_labels=None, font_scale=1.0,
        legend_font_scale=None, output_name='dim_with_priors_grid'):
    """
    2x2 grid combining :func:`plot_dimensionality_with_priors`'s panels
    for multiple priors into one figure with a single shared legend.

    Every panel is labeled in "units of SD" uniformly, including
    N_E_mu - whose scan step isn't a genuine standard deviation the way
    alpha_sigma_X/A/Y are for the other priors - since the four panels
    share one legend and all use the same scan-offset grid, so a
    per-panel wording distinction isn't practical here.

    Args:
        file_name (str): Consolidated dimensionality-results CSV.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)`` used to select/label scan offsets.
        var_names (sequence of str): Scanned priors to show, one per
            panel, in row-major order (2x2).
        share_y (bool): If True, all 4 panels also share the y-axis
            (CATE) scale, not just x (k). Off by default, since CATE
            ranges differ substantially in magnitude across priors.
        display_labels (dict or None): Per-call override for panel
            titles, keyed by entries in ``var_names``. Falls back to
            :data:`_PRIOR_DISPLAY_LABELS` for any prior not in this dict
            (or when the dict itself is omitted).
        font_scale (float): Multiplier on the default font size for every
            text element (title, axis labels/ticks, legend). See
            :func:`plot_cate_boxplot_grid` for the rationale.
        legend_font_scale (float or None): Multiplier on the *original*
            (unscaled) font size used for the legend text specifically,
            overriding ``font_scale`` for just the legend. ``None``
            keeps the legend scaling with everything else.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    display_labels = {**_PRIOR_DISPLAY_LABELS, **(display_labels or {})}
    prior_col = 'Modified prior'
    value_col = 'New value of modified prior'
    dim_col   = 'dimensionality'
    cate_fields = [
        ('Prior CATE (sample mean)', '--', ('orange', 'green')),
        ('Posterior CATE (sample mean)', '-', ('#D6604D', '#2166AC')),
    ]

    df = pd.read_csv(file_name)
    df[dim_col] = df['X_o'].apply(_parse_dimensionality)
    true_cate = df['True CATE (sample mean)'].mean()
    centers_all = SCAN_CENTERS if scan_centers is None else scan_centers

    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    base_font_size = plt.rcParams['font.size']
    legend_fontsize = (
        'small' if legend_font_scale is None
        else base_font_size * legend_font_scale)

    with plt.rc_context({'font.size': base_font_size * font_scale}):
        fig, axes = plt.subplots(
            2, 2, figsize=(panel_width * 2, panel_height * 2),
            sharex=True, sharey=share_y, squeeze=False)
        fig.subplots_adjust(hspace=0.3, wspace=0.25)

        legend_handles_labels = None

        for idx, prior_name in enumerate(var_names):
            ax = axes[idx // 2, idx % 2]
            this_prior_df = df[df[prior_col] == prior_name]
            grouped = this_prior_df.groupby([dim_col, value_col])

            dim_values = sorted(this_prior_df[dim_col].unique().tolist())
            prior_values = sorted(this_prior_df[value_col].unique().tolist())

            ref, step = centers_all.get(prior_name, (0.0, 1.0))
            abs_offsets = sorted(
                {abs(round((v - ref) / step)) for v in prior_values})

            for outcome_col, linestyle, (pos_color, neg_color) in cate_fields:
                agg_mean = grouped[outcome_col].mean().unstack(level=value_col)
                for pval in prior_values:
                    scan_offset = round((pval - ref) / step)
                    abs_offset = abs(scan_offset)
                    abs_rank = abs_offsets.index(abs_offset)

                    color = ('black' if scan_offset == 0 else
                             (pos_color if scan_offset > 0 else neg_color))
                    marker = _MARKERS_BY_ABS_RANK[abs_rank % len(_MARKERS_BY_ABS_RANK)]
                    lw, alpha, zo = _line_emphasis(abs_offset, abs_offsets)

                    y = agg_mean[pval].values
                    series = 'prior' if linestyle == '--' else 'posterior'
                    label = '{} ({})'.format(
                        _to_scan_label(prior_name, pval, scan_centers=centers_all),
                        series)
                    ax.plot(dim_values, y, color=color, marker=marker,
                            linestyle=linestyle, linewidth=lw, alpha=alpha,
                            zorder=zo, label=label)

            ax.axhline(true_cate, color='gray', linewidth=0.8,
                       linestyle=(0, (6, 6)), label='True CATE')
            ax.set_xticks(dim_values)
            ax.set_xticklabels([str(d) for d in dim_values])
            ax.set_title(display_labels.get(prior_name, prior_name))

            if legend_handles_labels is None:
                legend_handles_labels = ax.get_legend_handles_labels()

        for ax in axes[-1, :]:
            ax.set_xlabel('Number of covariates in X (k)')
        for ax in axes[:, 0]:
            ax.set_ylabel('Belief of CATE')

        fig.legend(*legend_handles_labels, title='Misalignment of prior mean',
                   loc='center left', bbox_to_anchor=(1.0, 0.5),
                   fontsize=legend_fontsize)

        plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
        plt.clf()


def plot_dimensionality_with_priors_1x4(
        file_name='./results/results_dimensionality.csv',
        scan_centers=None,
        var_names=('mu_A', 'N_E_mu', 'mu_X', 'mu_Y'),
        share_y=False, panel_width_scale=0.75,
        display_labels=None,
        output_name='dim_with_priors_1x4'):
    """
    Same panels and shared legend as
    :func:`plot_dimensionality_with_priors_grid`, but laid out in a
    single row (1x4) with a logarithmic (base-2) x-axis, so the k values
    (2, 4, 8, 16, 32 - consecutive powers of 2) are evenly spaced and the
    four narrower panels still read clearly.

    Args:
        file_name (str): Consolidated dimensionality-results CSV.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)`` used to select/label scan offsets.
        var_names (sequence of str): Scanned priors to show, one per
            panel, in order.
        share_y (bool): If True, all 4 panels also share the y-axis
            (CATE) scale, not just x (k). Off by default.
        panel_width_scale (float): Fraction of
            :data:`_CATE_BOXPLOT_PANEL_SIZE`'s width used per panel, so
            four panels in a row don't end up as wide as two rows of two.
        display_labels (dict or None): Per-call override for panel
            titles, keyed by entries in ``var_names``. Falls back to
            :data:`_PRIOR_DISPLAY_LABELS` for any prior not in this dict
            (or when the dict itself is omitted), so this only needs to
            name the priors whose title should differ from the shared
            default.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    display_labels = {**_PRIOR_DISPLAY_LABELS, **(display_labels or {})}
    prior_col = 'Modified prior'
    value_col = 'New value of modified prior'
    dim_col   = 'dimensionality'
    cate_fields = [
        ('Prior CATE (sample mean)', '--', ('orange', 'green')),
        ('Posterior CATE (sample mean)', '-', ('#D6604D', '#2166AC')),
    ]

    df = pd.read_csv(file_name)
    df[dim_col] = df['X_o'].apply(_parse_dimensionality)
    true_cate = df['True CATE (sample mean)'].mean()
    centers_all = SCAN_CENTERS if scan_centers is None else scan_centers

    n_cols = len(var_names)
    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    fig, axes = plt.subplots(
        1, n_cols, figsize=(panel_width * panel_width_scale * n_cols, panel_height),
        sharex=True, sharey=share_y, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(wspace=0.25)

    legend_handles_labels = None

    for idx, prior_name in enumerate(var_names):
        ax = axes[idx]
        this_prior_df = df[df[prior_col] == prior_name]
        grouped = this_prior_df.groupby([dim_col, value_col])

        dim_values = sorted(this_prior_df[dim_col].unique().tolist())
        prior_values = sorted(this_prior_df[value_col].unique().tolist())

        ref, step = centers_all.get(prior_name, (0.0, 1.0))
        abs_offsets = sorted(
            {abs(round((v - ref) / step)) for v in prior_values})

        for outcome_col, linestyle, (pos_color, neg_color) in cate_fields:
            agg_mean = grouped[outcome_col].mean().unstack(level=value_col)
            for pval in prior_values:
                scan_offset = round((pval - ref) / step)
                abs_offset = abs(scan_offset)
                abs_rank = abs_offsets.index(abs_offset)

                color = ('black' if scan_offset == 0 else
                         (pos_color if scan_offset > 0 else neg_color))
                marker = _MARKERS_BY_ABS_RANK[abs_rank % len(_MARKERS_BY_ABS_RANK)]
                lw, alpha, zo = _line_emphasis(abs_offset, abs_offsets)

                y = agg_mean[pval].values
                series = 'prior' if linestyle == '--' else 'posterior'
                label = '{} ({})'.format(
                    _to_scan_label(prior_name, pval, scan_centers=centers_all),
                    series)
                ax.plot(dim_values, y, color=color, marker=marker,
                        linestyle=linestyle, linewidth=lw, alpha=alpha,
                        zorder=zo, label=label)

        ax.axhline(true_cate, color='gray', linewidth=0.8,
                   linestyle=(0, (6, 6)), label='True CATE')
        ax.set_xscale('log', base=2)
        ax.set_xticks(dim_values)
        ax.set_xticklabels([str(d) for d in dim_values])
        ax.minorticks_off()
        ax.set_title(display_labels.get(prior_name, prior_name))
        ax.set_xlabel('Number of covariates in X (k)')

        if legend_handles_labels is None:
            legend_handles_labels = ax.get_legend_handles_labels()

    axes[0].set_ylabel('CATE (sample mean)')

    fig.legend(*legend_handles_labels, title='Misalignment of prior mean',
               loc='center left', bbox_to_anchor=(1.0, 0.5),
               fontsize='small')

    plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
    plt.clf()


def plot_dimensionality_row_grid(
        file_name='./results/results_dimensionality.csv',
        scan_centers=None, var_names=('mu_Y', 'mu_X', 'mu_A'),
        output_name='dim_row_grid'):
    """
    Combine :func:`plot_dimensionality`'s per-prior panels into a single
    1xN figure instead of one file per prior. Same panel content
    (posterior CATE vs dimensionality, one line per misalignment value);
    the legend (shared across panels, since scan-offset labels are the
    same regardless of prior) is placed inside the rightmost panel.

    Args:
        file_name (str): Consolidated dimensionality-results CSV.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)`` used to label scan offsets.
        var_names (sequence of str): Scanned priors to show, one per
            column, in order.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    prior_col   = 'Modified prior'
    value_col   = 'New value of modified prior'
    outcome_col = 'Posterior CATE (sample mean)'
    dim_col     = 'dimensionality'

    df = pd.read_csv(file_name)
    df[dim_col] = df['X_o'].apply(_parse_dimensionality)
    true_cate = df['True CATE (sample mean)'].mean()

    ncols = len(var_names)
    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    fig, axes = plt.subplots(
        1, ncols, figsize=(panel_width * ncols, panel_height), squeeze=False)
    axes = axes[0]

    for col, prior_name in enumerate(var_names):
        prior_df = df[df[prior_col] == prior_name]
        grouped  = prior_df.groupby([dim_col, value_col])
        agg_mean = grouped[outcome_col].mean().unstack(level=value_col)

        dim_values   = sorted(agg_mean.index.tolist())
        prior_values = sorted(agg_mean.columns.tolist())

        centers = SCAN_CENTERS if scan_centers is None else scan_centers
        ref, step = centers.get(prior_name, (0.0, 1.0))
        abs_offsets = sorted({abs(round((v - ref) / step)) for v in prior_values})

        ax = axes[col]
        for pval in prior_values:
            scan_offset = round((pval - ref) / step)
            abs_offset = abs(scan_offset)
            abs_rank = abs_offsets.index(abs_offset)

            color = ('black' if scan_offset == 0 else
                     ('#D6604D' if scan_offset > 0 else '#2166AC'))
            marker = _MARKERS_BY_ABS_RANK[abs_rank % len(_MARKERS_BY_ABS_RANK)]
            lw, alpha, zo = _line_emphasis(abs_offset, abs_offsets)

            y = agg_mean[pval].values
            ax.plot(dim_values, y,
                    color=color, marker=marker, linewidth=lw,
                    alpha=alpha, zorder=zo,
                    label=_to_scan_label(
                        prior_name, pval, scan_centers=centers))

        ax.axhline(true_cate, color='gray', linewidth=0.8,
                   linestyle=(0, (6, 6)), label='True CATE')

        ax.set_xticks(dim_values)
        ax.set_xticklabels([str(d) for d in dim_values])
        ax.set_xlabel('Number of covariates in X (k)')
        ax.set_title(_PRIOR_DISPLAY_LABELS.get(prior_name, prior_name))
        if col == 0:
            ax.set_ylabel('Posterior CATE (sample mean)')

    axes[-1].legend(title='Misalignment of prior mean', loc='center left',
                    bbox_to_anchor=(1.02, 0.5), borderaxespad=0)

    plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
    plt.clf()


def plot_dimensionality_improvement(
        file_name='./results/results_dimensionality.csv',
        scan_centers=None):
    """
    Plot prior and posterior CATE against covariate dimensionality.

    One panel is produced for every scanned value of each prior family.
    Bands show total uncertainty (within-run sampling variance combined
    with between-replicate variance via the law of total variance, the
    same mixture used for the main experiment's CATE panels; see
    :func:`_mixture_moments`).

    Args:
        file_name (str): Consolidated dimensionality-results CSV.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)`` used to label scan offsets.
    """
    prior_col = 'Modified prior'
    value_col = 'New value of modified prior'
    dim_col   = 'dimensionality'
    cate_fields = [
        ('Prior CATE (sample mean)',
         'Prior CATE Standard Deviation (sample estimate)'),
        ('Posterior CATE (sample mean)',
         'Posterior CATE Standard Deviation (sample estimate)'),
    ]

    df = pd.read_csv(file_name)
    df[dim_col]  = df['X_o'].apply(_parse_dimensionality)
    true_cate    = df['True CATE (sample mean)'].mean()

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # The dense scan can carry up to 61 misalignment values per prior; a
    # fixed 3x3 grid instead shows the 9 points from the original,
    # narrower registered scan (SCAN_DEVIATIONS plus the +-30 endpoints).
    canonical_deviations = (-30, -10, -3, -1, 0, 1, 3, 10, 30)
    ncols = nrows = 3

    for prior_name, prior_df in df.groupby(prior_col):
        centers = SCAN_CENTERS if scan_centers is None else scan_centers
        ref, step = centers.get(prior_name, (0.0, 1.0))

        dim_values   = sorted(prior_df[dim_col].unique().tolist())
        all_prior_values = sorted(
            prior_df[value_col].unique().tolist(),
            key=lambda v: round((v - ref) / step))
        prior_values = [
            v for v in all_prior_values
            if round((v - ref) / step) in canonical_deviations
        ]

        n_plots = len(prior_values)
        panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(panel_width * ncols, panel_height * nrows),
            sharex=True, sharey=True)

        for idx, pval in enumerate(prior_values):
            ax    = axes.flat[idx]
            label = _to_scan_label(
                prior_name, pval, scan_centers=centers)
            panel_df = prior_df[prior_df[value_col] == pval]

            for color, linestyle, series_label, (mean_col, std_col) in zip(
                    colors, ('--', '-'), ('Prior', 'Posterior'), cate_fields):
                summary = _mixture_moments(panel_df, dim_col, mean_col, std_col)
                x    = summary.index.values
                mean = summary['mean'].values
                std  = summary['std'].values
                ax.plot(x, mean, color=color, linestyle=linestyle, marker='o',
                        label=series_label if idx == 0 else '_nolegend_')
                ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color)
            ax.axhline(true_cate, color='gray', linewidth=0.8,
                       linestyle=(0, (6, 6)),
                       label='True CATE' if idx == 0 else '_nolegend_')

            ax.set_title(label)
            ax.set_xticks(dim_values)
            ax.set_xticklabels([str(d) for d in dim_values])

        for idx in range(n_plots, nrows * ncols):
            axes.flat[idx].set_visible(False)

        axes = np.asarray(axes).reshape(nrows, ncols)
        for ax in axes[:, 0]:
            ax.set_ylabel('CATE (sample mean)')
        for ax in axes[-1, :]:
            ax.set_xlabel('Number of covariates in X (k)')

        fig.suptitle('CATE estimation error vs dimensionality — {}'.format(prior_name))
        fig.legend(*axes.flat[0].get_legend_handles_labels(),
                   loc='lower right', bbox_to_anchor=(0.98, 0.02))

        plt.savefig('./fig/dim_improvement_{}.pdf'.format(prior_name), bbox_inches='tight')
        plt.clf()


def plot_dimensionality_improvement_grid(
        file_name='./results/results_dimensionality.csv',
        scan_centers=None, deviations=(-10, 0, 10),
        var_names=('mu_A', 'mu_X', 'mu_Y', 'N_E_mu'),
        display_labels=None, font_scale=1.0, legend_font_scale=None,
        output_name='dim_improvement_grid'):
    """
    Combined dim_improvement grid: one row per scanned prior, one column
    per selected misalignment deviation. Same panel content as
    :func:`plot_dimensionality_improvement` (prior/posterior CATE vs
    dimensionality with total-uncertainty bands), in a single figure
    instead of one file per prior.

    Args:
        file_name (str): Consolidated dimensionality-results CSV.
        scan_centers (dict or None): Optional mapping from prior name to
            ``(center, step)`` used to select/label scan offsets.
        deviations (sequence of int): Scan offsets to show, one per
            column.
        var_names (sequence of str): Scanned priors to show, one per row.
        display_labels (dict or None): Per-call override for row labels,
            keyed by entries in ``var_names``. Falls back to
            :data:`_PRIOR_DISPLAY_LABELS` for any prior not in this dict
            (or when the dict itself is omitted).
        font_scale (float): Multiplier on the default font size for every
            text element (title, axis labels/ticks, legend). See
            :func:`plot_cate_boxplot_grid` for the rationale.
        legend_font_scale (float or None): Multiplier on the *original*
            (unscaled) font size used for the legend text specifically,
            overriding ``font_scale`` for just the legend. ``None``
            keeps the legend scaling with everything else.
        output_name (str): Output file stem; saved to
            ``./fig/{output_name}.pdf``.
    """
    display_labels = {**_PRIOR_DISPLAY_LABELS, **(display_labels or {})}
    prior_col = 'Modified prior'
    value_col = 'New value of modified prior'
    dim_col   = 'dimensionality'
    cate_fields = [
        ('Prior CATE (sample mean)',
         'Prior CATE Standard Deviation (sample estimate)'),
        ('Posterior CATE (sample mean)',
         'Posterior CATE Standard Deviation (sample estimate)'),
    ]

    df = pd.read_csv(file_name)
    df[dim_col] = df['X_o'].apply(_parse_dimensionality)
    true_cate = df['True CATE (sample mean)'].mean()
    dim_values = sorted(df[dim_col].unique().tolist())

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    nrows, ncols = len(var_names), len(deviations)
    panel_width, panel_height = _CATE_BOXPLOT_PANEL_SIZE
    base_font_size = plt.rcParams['font.size']
    legend_fontsize = (
        'small' if legend_font_scale is None
        else base_font_size * legend_font_scale)

    with plt.rc_context({'font.size': base_font_size * font_scale}):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(panel_width * ncols, panel_height * nrows),
            sharex=True, sharey='row')

        for row, prior_name in enumerate(var_names):
            centers = SCAN_CENTERS if scan_centers is None else scan_centers
            ref, step = centers.get(prior_name, (0.0, 1.0))
            prior_df = df[df[prior_col] == prior_name]
            candidates = prior_df[value_col].unique()

            for col, deviation in enumerate(deviations):
                pval = min(
                    candidates,
                    key=lambda v: abs(round((v - ref) / step) - deviation))
                panel_df = prior_df[prior_df[value_col] == pval]
                ax = axes[row, col]
                is_first_panel = (row == 0 and col == 0)

                for color, linestyle, series_label, (mean_col, std_col) in zip(
                        colors, ('--', '-'), ('Prior', 'Posterior'), cate_fields):
                    summary = _mixture_moments(panel_df, dim_col, mean_col, std_col)
                    x    = summary.index.values
                    mean = summary['mean'].values
                    std  = summary['std'].values
                    ax.plot(x, mean, color=color, linestyle=linestyle, marker='o',
                            label=series_label if is_first_panel else '_nolegend_')
                    ax.fill_between(x, mean - std, mean + std, alpha=0.2, color=color)
                ax.axhline(true_cate, color='gray', linewidth=0.8,
                           linestyle=(0, (6, 6)),
                           label='True CATE' if is_first_panel else '_nolegend_')

                if row == 0:
                    ax.set_title(_to_scan_label(
                        prior_name, pval, scan_centers=centers))
                ax.set_xticks(dim_values)
                ax.set_xticklabels([str(d) for d in dim_values])
                if col == 0:
                    ax.set_ylabel('{}\nBelief of CATE'.format(
                        display_labels.get(prior_name, prior_name)))
                if row == nrows - 1:
                    ax.set_xlabel('Number of covariates in X (k)')

        axes[0, ncols - 1].legend(
            *axes[0, 0].get_legend_handles_labels(), loc='best',
            fontsize=legend_fontsize)

        plt.savefig('./fig/{}.pdf'.format(output_name), bbox_inches='tight')
        plt.clf()
