"""
try_gated_correction.py

Experiment 6: Signal-Quality Gated ML Correction
Tests the hypothesis that ML corrections help when conditions are degraded (e.g. Fold 3),
but hurt when conditions are clean (Folds 1 & 2).

Gating Rule:
- IF signal quality is GOOD (e.g. pdop <= threshold or inter-stream agreement is high):
    Output pure Stage 1 Physics Baseline (0.0 correction).
- IF signal quality is DEGRADED:
    Apply ML residual correction model.

STRICT SAFETY RULE:
Evaluates under Leave-One-Round-Out (LORO) CV across all 3 folds.
Gating thresholds are evaluated across physical metrics (PDOP, SPP-B2B disagreement, SNR).
"""

import sys
import numpy as np
import pandas as pd
from pyproj import Geod

from train_fusion_model import load_round, FEATURE_COLUMNS, local_enu_to_latlon

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAVE_XGB = False

GEOD = Geod(ellps="WGS84")


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def fit_predict_gated_percentile(train_df, test_df, gate_feature, percentile, target_col):
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df[target_col].to_numpy()
    X_test = test_df[FEATURE_COLUMNS].to_numpy()

    if HAVE_XGB:
        model = XGBRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, reg_lambda=2.0)
    else:
        model = HistGradientBoostingRegressor(max_depth=2, max_iter=100)

    model.fit(X_train, y_train)
    raw_preds = model.predict(X_test)

    # Compute threshold on TRAIN fold only (zero leakage)
    thresh = np.percentile(train_df[gate_feature].dropna(), percentile)
    degraded_mask = (test_df[gate_feature].fillna(0) > thresh).to_numpy()

    gated_preds = np.where(degraded_mask, raw_preds, 0.0)
    return gated_preds, np.mean(degraded_mask), thresh


def run_gated_experiment(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    gate_configs = [
        ("d_spp_b2b_m", 70),
        ("d_spp_b2b_m", 80),
        ("d_spp_b2b_m", 90),
        ("d_spp_b2b_m", 95),
        ("pdop", 80),
        ("pdop", 90),
    ]

    print("==========================================================================")
    print("      EXPERIMENT 6: SIGNAL-QUALITY GATED ML CORRECTION BENCHMARK         ")
    print("==========================================================================")

    for feat, pct in gate_configs:
        print(f"\n--- Gating Rule: [{feat} trigger at {pct}th percentile of Train Fold] ---")
        all_h, all_base_h = [], []

        for test_idx in sorted(rounds.keys()):
            train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
            test_df = rounds[test_idx]

            pred_east, deg_pct_e, thresh_e = fit_predict_gated_percentile(train_df, test_df, feat, pct, "target_east_m")
            pred_north, _, _ = fit_predict_gated_percentile(train_df, test_df, feat, pct, "target_north_m")
            pred_up, _, _ = fit_predict_gated_percentile(train_df, test_df, feat, pct, "target_up_m")

            corr_lat, corr_lon, _ = local_enu_to_latlon(
                pred_east, pred_north, pred_up,
                test_df["weighted_lat"].to_numpy(), test_df["weighted_lon"].to_numpy(),
                test_df["weighted_height"].to_numpy()
            )

            h_err = np.array([
                horizontal_distance_m(corr_lat[k], corr_lon[k], test_df["truth_lat"].iloc[k], test_df["truth_lon"].iloc[k])
                for k in range(len(test_df))
            ])
            base_h = test_df["weighted_horizontal_error_m"].to_numpy()

            all_h.append(h_err)
            all_base_h.append(base_h)

            change = 100 * (1 - h_err.mean() / base_h.mean())
            print(f"  Fold {test_idx}: Baseline={base_h.mean():.3f}m | GatedModel={h_err.mean():.3f}m ({change:+.1f}%) | Thresh={thresh_e:.2f} | Triggered: {deg_pct_e*100:.1f}% epochs")

        pooled_h = np.concatenate(all_h)
        pooled_base = np.concatenate(all_base_h)
        pooled_change = 100 * (1 - pooled_h.mean() / pooled_base.mean())
        print(f"  Pooled ({feat} > P{pct}): Baseline={pooled_base.mean():.3f}m | GatedModel={pooled_h.mean():.3f}m ({pooled_change:+.1f}%)")


if __name__ == "__main__":
    import os
    if len(sys.argv) == 7:
        round_files = sys.argv[1:]
    else:
        base_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
        round_files = [
            os.path.join(base_dir, "Round1 1026-1035", "round1_fusion_dataset.csv"),
            os.path.join(base_dir, "Round1 1026-1035", "round1_baseline_error.csv"),
            os.path.join(base_dir, "Round2 1049-1057", "round2_fusion_dataset.csv"),
            os.path.join(base_dir, "Round2 1049-1057", "round2_baseline_error.csv"),
            os.path.join(base_dir, "Round3 1105-1111", "round3_fusion_dataset.csv"),
            os.path.join(base_dir, "Round3 1105-1111", "round3_baseline_error.csv"),
        ]
    run_gated_experiment(round_files)
