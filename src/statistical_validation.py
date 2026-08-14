"""
statistical_validation.py

Core Inferential Statistics and Metrological Validation Engine for GNSS & Trajectory Estimation.
Provides rigorous hypothesis testing, block bootstrapping for autocorrelated time series,
variance collapse diagnostics, filter innovation consistency (NIS/NEES chi-square tests),
and prediction interval coverage calibration.
"""

import numpy as np
from scipy import stats


def block_bootstrap_diff(err_a, err_b, metric_fn=np.mean, block_size=10, n_bootstraps=2000, alpha=0.05, seed=42):
    """
    Computes a stationary/moving block bootstrap 95% Confidence Interval for the difference
    in a metric: Metric(Model B) - Metric(Model A).
    
    A negative difference means Model B has lower error than Model A.
    If the CI contains 0.0, the difference is statistically indistinguishable from zero.
    
    block_size accounts for serial autocorrelation in kinematic GNSS epochs.
    """
    np.random.seed(seed)
    err_a = np.asarray(err_a, dtype=float)
    err_b = np.asarray(err_b, dtype=float)
    n = len(err_a)
    assert len(err_b) == n, "Error arrays must have identical length"
    
    observed_metric_a = metric_fn(err_a)
    observed_metric_b = metric_fn(err_b)
    observed_diff = observed_metric_b - observed_metric_a
    
    # Generate block bootstrap resamples
    n_blocks = int(np.ceil(n / block_size))
    boot_diffs = []
    
    for _ in range(n_bootstraps):
        start_indices = np.random.randint(0, max(1, n - block_size + 1), size=n_blocks)
        indices = np.concatenate([np.arange(start, min(start + block_size, n)) for start in start_indices])[:n]
        
        sample_a = err_a[indices]
        sample_b = err_b[indices]
        
        boot_diff = metric_fn(sample_b) - metric_fn(sample_a)
        boot_diffs.append(boot_diff)
        
    boot_diffs = np.array(boot_diffs)
    ci_lower = np.percentile(boot_diffs, 100 * (alpha / 2))
    ci_upper = np.percentile(boot_diffs, 100 * (1 - alpha / 2))
    
    # Statistical significance at alpha level
    is_significant = not (ci_lower <= 0.0 <= ci_upper)
    
    return {
        "observed_metric_a": float(observed_metric_a),
        "observed_metric_b": float(observed_metric_b),
        "observed_diff": float(observed_diff),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "is_significant": bool(is_significant),
        "verdict": "Statistically Significant" if is_significant else "Indistinguishable from Zero (Noise)"
    }


def rmse_metric(errs):
    """Computes Root Mean Square Error."""
    return np.sqrt(np.mean(np.square(errs)))


def mae_metric(errs):
    """Computes Mean Absolute Error."""
    return np.mean(errs)


def median_metric(errs):
    """Computes Median Error."""
    return np.median(errs)


def wilcoxon_paired_test(err_a, err_b):
    """
    Non-parametric paired Wilcoxon Signed-Rank Test.
    Tests H0: The distribution of errors between Model A and Model B is identical.
    """
    err_a = np.asarray(err_a, dtype=float)
    err_b = np.asarray(err_b, dtype=float)
    diff = err_b - err_a
    
    # Remove exact ties (diff == 0)
    nonzero_diff = diff[diff != 0]
    if len(nonzero_diff) < 10:
        return {"statistic": 0.0, "p_value": 1.0, "is_significant": False}
        
    res = stats.wilcoxon(nonzero_diff, alternative='two-sided')
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "is_significant": bool(res.pvalue < 0.01)
    }


def cv_stability_analysis(fold_metrics):
    """
    Evaluates cross-validation fold variance and stability.
    fold_metrics: dict or list of metric values across folds (e.g. [0.76, 0.84, 2.83])
    """
    vals = np.array(list(fold_metrics.values()) if isinstance(fold_metrics, dict) else fold_metrics, dtype=float)
    mean_val = np.mean(vals)
    std_val = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
    cv_ratio = std_val / (mean_val + 1e-9)
    max_to_min_ratio = np.max(vals) / (np.min(vals) + 1e-9)
    
    is_stable = cv_ratio <= 0.25 and max_to_min_ratio <= 2.0
    
    return {
        "mean": float(mean_val),
        "std": float(std_val),
        "cv_ratio": float(cv_ratio),
        "max_min_ratio": float(max_to_min_ratio),
        "is_stable": bool(is_stable),
        "diagnosis": "Stable CV" if is_stable else f"High Non-Stationarity ({max_to_min_ratio:.1f}x Fold Disparity)"
    }


def check_prediction_collapse(y_true, y_pred, min_variance_ratio=0.15):
    """
    Proactively checks whether a regression model collapsed into predicting
    the conditional mean (flatlining / zero variance).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    var_true = float(np.var(y_true))
    var_pred = float(np.var(y_pred))
    var_ratio = var_pred / (var_true + 1e-9)
    
    iqr_true = float(np.percentile(y_true, 75) - np.percentile(y_true, 25))
    iqr_pred = float(np.percentile(y_pred, 75) - np.percentile(y_pred, 25))
    iqr_ratio = iqr_pred / (iqr_true + 1e-9)
    
    is_collapsed = (var_ratio < min_variance_ratio) or (iqr_ratio < min_variance_ratio)
    
    return {
        "var_true": var_true,
        "var_pred": var_pred,
        "variance_ratio": var_ratio,
        "iqr_true": iqr_true,
        "iqr_pred": iqr_pred,
        "iqr_ratio": iqr_ratio,
        "is_collapsed": bool(is_collapsed),
        "status": "COLLAPSED (Mean Predictor)" if is_collapsed else "HEALTHY DYNAMIC RANGE"
    }


def validate_filter_nis(innovations, innovation_covariances, dof=2, alpha=0.05):
    """
    Evaluates Normalized Innovation Squared (NIS) for Kalman/RTS filters.
    NIS_k = v_k^T * S_k^(-1) * v_k ~ ChiSquare(dof).
    
    Tests whether the filter's theoretical measurement covariance S_k is consistent
    with empirical innovation residuals.
    """
    nis_values = []
    for v, S in zip(innovations, innovation_covariances):
        v = np.asarray(v, dtype=float).reshape(-1, 1)
        S = np.asarray(S, dtype=float)
        try:
            val = float(v.T @ np.linalg.inv(S) @ v)
            nis_values.append(val)
        except np.linalg.LinAlgError:
            continue
            
    nis_values = np.array(nis_values)
    n = len(nis_values)
    mean_nis = float(np.mean(nis_values))
    
    # Chi-square two-sided confidence bounds for the sample mean NIS
    lower_bound = float(stats.chi2.ppf(alpha / 2, df=n * dof) / n)
    upper_bound = float(stats.chi2.ppf(1 - alpha / 2, df=n * dof) / n)
    
    is_consistent = lower_bound <= mean_nis <= upper_bound
    
    if is_consistent:
        diagnosis = "Filter Covariance Well-Calibrated"
    elif mean_nis > upper_bound:
        diagnosis = "Filter is OVERCONFIDENT (P/R covariance too small / underestimating error)"
    else:
        diagnosis = "Filter is UNDERCONFIDENT (P/R covariance too loose)"
        
    return {
        "mean_nis": mean_nis,
        "expected_dof": dof,
        "chi2_ci_95": (lower_bound, upper_bound),
        "is_consistent": bool(is_consistent),
        "diagnosis": diagnosis,
        "nis_series": nis_values
    }


def check_uncertainty_coverage(y_true, y_lower, y_upper, nominal_level=0.80, tolerance=0.05):
    """
    Calculates empirical prediction interval coverage and sharpness.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)
    
    inside = (y_true >= y_lower) & (y_true <= y_upper)
    empirical_coverage = float(np.mean(inside))
    mean_width = float(np.mean(y_upper - y_lower))
    median_width = float(np.median(y_upper - y_lower))
    
    is_calibrated = abs(empirical_coverage - nominal_level) <= tolerance
    
    return {
        "nominal_level": float(nominal_level),
        "empirical_coverage": float(empirical_coverage),
        "coverage_error": float(empirical_coverage - nominal_level),
        "mean_interval_width": mean_width,
        "median_interval_width": median_width,
        "is_calibrated": bool(is_calibrated),
        "verdict": "Well-Calibrated" if is_calibrated else ("Under-Covered (Overconfident)" if empirical_coverage < nominal_level else "Over-Covered (Too Wide)")
    }


def metrological_noise_floor_check(claimed_gain_m, reference_std_m):
    """
    Evaluates whether a claimed positioning improvement exceeds the metrological
    uncertainty floor of the reference ground truth sensor.
    """
    claimed_gain_m = float(claimed_gain_m)
    reference_std_m = float(reference_std_m)
    
    # 2-sigma threshold
    noise_floor_m = 2.0 * reference_std_m
    is_above_floor = claimed_gain_m > noise_floor_m
    snr_db = 20 * np.log10(max(claimed_gain_m, 1e-6) / (reference_std_m + 1e-6))
    
    return {
        "claimed_gain_m": claimed_gain_m,
        "reference_std_m": reference_std_m,
        "noise_floor_2sigma_m": noise_floor_m,
        "signal_to_noise_db": float(snr_db),
        "is_provable": bool(is_above_floor),
        "verdict": "Statistically Provable" if is_above_floor else "Unverifiable (Swallowed by Reference Noise Floor)"
    }
