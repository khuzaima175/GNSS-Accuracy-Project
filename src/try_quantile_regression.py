"""
try_quantile_regression.py

Experiment 5: Quantile Regression & Bound Prediction
Tests whether GNSS horizontal error bounds (10th, 50th, 90th quantiles) are predictable
even when point estimates are noise-dominated.

EVALUATION CRITERIA:
Judged on Calibration (target: ~80% of actual errors contained within [Q10, Q90])
and Average Interval Width (meters), NOT point prediction mean error.
"""

import sys
import numpy as np
import pandas as pd
from pyproj import Geod

from train_fusion_model import load_round, FEATURE_COLUMNS, local_enu_to_latlon

try:
    from xgboost import XGBRegressor
    HAVE_XGB_QUANTILE = True
except ImportError:
    HAVE_XGB_QUANTILE = False

GEOD = Geod(ellps="WGS84")


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def fit_quantile_model(X_train, y_train, alpha):
    if HAVE_XGB_QUANTILE:
        model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            reg_lambda=2.0,
            subsample=0.8
        )
    else:
        from sklearn.ensemble import GradientBoostingRegressor
        model = GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=100, max_depth=3)
        
    model.fit(X_train, y_train)
    return model


def run_experiment_5(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    results = {}
    all_coverage, all_widths, all_actual_h = [], [], []

    print("\n--- Quantile Regression Envelope (Q10 / Q50 / Q90) LORO CV ---")
    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx]

        X_tr = train_df[FEATURE_COLUMNS].to_numpy()
        X_te = test_df[FEATURE_COLUMNS].to_numpy()

        # Compute actual baseline error magnitude (meters) as target
        y_tr_h = train_df["weighted_horizontal_error_m"].to_numpy()
        y_te_h = test_df["weighted_horizontal_error_m"].to_numpy()

        m_q10 = fit_quantile_model(X_tr, y_tr_h, 0.10)
        m_q50 = fit_quantile_model(X_tr, y_tr_h, 0.50)
        m_q90 = fit_quantile_model(X_tr, y_tr_h, 0.90)

        p_q10 = m_q10.predict(X_te)
        p_q50 = m_q50.predict(X_te)
        p_q90 = m_q90.predict(X_te)

        # Enforce monotonic quantile order
        p_q10 = np.minimum(p_q10, p_q50)
        p_q90 = np.maximum(p_q90, p_q50)

        # Calculate interval calibration: proportion of actual errors inside [Q10, Q90]
        inside = (y_te_h >= p_q10) & (y_te_h <= p_q90)
        coverage_pct = 100.0 * np.mean(inside)
        interval_width_m = np.mean(p_q90 - p_q10)

        all_coverage.append(inside)
        all_widths.append(p_q90 - p_q10)
        all_actual_h.append(y_te_h)

        results[f"Fold_{test_idx}"] = {
            "n": len(test_df),
            "target_coverage_pct": 80.0,
            "actual_coverage_pct": coverage_pct,
            "mean_interval_width_m": interval_width_m,
            "median_predicted_q50_m": np.median(p_q50),
            "actual_error_median_m": np.median(y_te_h)
        }
        print(f"  Fold {test_idx}: Coverage={coverage_pct:.1f}% (target 80%) | Width={interval_width_m:.3f}m | PredQ50={np.median(p_q50):.3f}m vs ActualMed={np.median(y_te_h):.3f}m")

    pooled_coverage = 100.0 * np.mean(np.concatenate(all_coverage))
    pooled_width = np.mean(np.concatenate(all_widths))

    results["Pooled"] = {
        "actual_coverage_pct": pooled_coverage,
        "mean_interval_width_m": pooled_width
    }
    print(f"  Pooled: Coverage={pooled_coverage:.1f}% | Avg Interval Width={pooled_width:.3f}m")
    return results


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python try_quantile_regression.py round1_fusion.csv round1_base.csv round2_fusion.csv round2_base.csv round3_fusion.csv round3_base.csv")
        sys.exit(1)
    run_experiment_5(sys.argv[1:])
