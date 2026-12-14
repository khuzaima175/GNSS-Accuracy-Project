"""
conformal_uncertainty.py

Conformalized Quantile Regression (CQR, Romano et al. 2019) and
Online Adaptive Conformal Inference (ACI, Gibbs & Candès 2021)
for calibrated GNSS positioning error intervals under distribution shift.
"""

import numpy as np


def compute_cqr_scores(y_true, q_lo, q_hi):
    """Computes signed CQR non-conformity scores: max(q_lo - y, y - q_hi)."""
    y_true = np.asarray(y_true, dtype=float)
    q_lo = np.asarray(q_lo, dtype=float)
    q_hi = np.maximum(np.asarray(q_hi, dtype=float), q_lo)
    return np.maximum(q_lo - y_true, y_true - q_hi)


def conformal_cqr_calibrate(cal_y, cal_lo, cal_hi, test_lo, test_hi, alpha=0.20, non_negative=True):
    """Applies finite-sample Split-CQR calibration to quantile prediction intervals.

    Parameters
    ----------
    cal_y, cal_lo, cal_hi : array-like
        Calibration targets and lower/upper quantile predictions.
    test_lo, test_hi : array-like
        Test lower/upper quantile predictions to calibrate.
    alpha : float
        Miscoverage level (e.g. 0.20 for 80% target coverage).
    non_negative : bool
        If True, clamps calibrated lower bound at 0.0 (for non-negative error metrics).

    Returns
    -------
    tuple : (cal_test_lo, cal_test_hi, q_hat)
    """
    scores = compute_cqr_scores(cal_y, cal_lo, cal_hi)
    n_cal = len(scores)
    if n_cal == 0:
        raise ValueError("Calibration set must be non-empty.")

    q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
    q_hat = float(np.quantile(scores, q_level, method="higher"))

    t_lo = np.asarray(test_lo, dtype=float)
    t_hi = np.maximum(np.asarray(test_hi, dtype=float), t_lo)

    out_lo = t_lo - q_hat
    if non_negative:
        out_lo = np.maximum(0.0, out_lo)
    out_hi = t_hi + q_hat
    return out_lo, out_hi, q_hat


def adaptive_conformal_inference(
    y_stream,
    lo_stream,
    hi_stream,
    cal_scores,
    alpha=0.20,
    gamma=0.05,
    non_negative=True,
):
    """Runs strictly causal Online Adaptive Conformal Inference (ACI).

    Updates the adaptive miscoverage level alpha_t sequentially using only past
    observed miscoverage indicators:
        alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), 0.005, 0.95)
    """
    y_arr = np.asarray(y_stream, dtype=float)
    lo_arr = np.asarray(lo_stream, dtype=float)
    hi_arr = np.maximum(np.asarray(hi_stream, dtype=float), lo_arr)
    scores = np.asarray(cal_scores, dtype=float)
    if len(scores) == 0:
        raise ValueError("Calibration scores must be non-empty.")

    n = len(y_arr)
    aci_lo = np.zeros(n, dtype=float)
    aci_hi = np.zeros(n, dtype=float)
    alpha_trace = np.zeros(n, dtype=float)

    alpha_t = float(alpha)
    for i in range(n):
        alpha_trace[i] = alpha_t
        lvl = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
        q_i = float(np.quantile(scores, lvl))
        lo_i = lo_arr[i] - q_i
        if non_negative:
            lo_i = max(0.0, lo_i)
        hi_i = hi_arr[i] + q_i
        aci_lo[i] = lo_i
        aci_hi[i] = hi_i

        err_i = 1.0 if (y_arr[i] < lo_i or y_arr[i] > hi_i) else 0.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_i), 0.005, 0.95))

    return aci_lo, aci_hi, alpha_trace
