"""
try_delta_features.py

Experiment 2: Rate-of-Change & Differencing Features
Tests whether epoch-to-epoch changes (1st & 2nd order time derivatives of signal quality,
stream disagreement, and dynamics) capture noise dynamics better than absolute values.

STRICT SAFETY RULE:
Delta features are computed strictly WITHIN each round before concatenation,
preventing synthetic boundary leaks across separate drives.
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

DELTA_BASE_COLS = [
    "d_spp_b2b_m", "d_spp_l5_m", "d_b2b_l5_m",
    "dv_spp_b2b_m", "dv_spp_l5_m", "dv_b2b_l5_m",
    "snr_mean", "snr_std", "pdop", "vdop",
    "speed_mps", "heading_deg"
]


def add_delta_features(df):
    """Computes first and second derivatives strictly within a single round dataframe."""
    df = df.copy().sort_values("timestamp_utc").reset_index(drop=True)
    initial_len = len(df)

    new_cols = {}
    for col in DELTA_BASE_COLS:
        if col in df.columns:
            d1 = df[col].diff(1)
            d2 = d1.diff(1)
            new_cols[f"{col}_delta1"] = d1
            new_cols[f"{col}_delta2"] = d2

    delta_df = pd.DataFrame(new_cols, index=df.index)

    # Boundary leak assertion check
    if len(DELTA_BASE_COLS) > 0:
        first_val = delta_df[f"{DELTA_BASE_COLS[0]}_delta1"].iloc[0]
        assert pd.isna(first_val), f"Boundary leak detected! Row 0 delta is not NaN: {first_val}"

    res = pd.concat([df, delta_df], axis=1)
    res = res.dropna(subset=[c for c in delta_df.columns]).reset_index(drop=True)
    print(f"  Added {len(delta_df.columns)} delta features. Kept {len(res)}/{initial_len} epochs after dropping NaNs.")
    return res


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def fit_predict_delta(train_df, test_df, feature_cols, target_col):
    X_train = train_df[feature_cols].to_numpy()
    y_train = train_df[target_col].to_numpy()
    X_test = test_df[feature_cols].to_numpy()

    if HAVE_XGB:
        model = XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            reg_lambda=2.0,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=20,
            eval_metric="rmse",
        )
        n = len(train_df)
        val_size = max(20, int(0.15 * n))
        X_fit, y_fit = X_train[:-val_size], y_train[:-val_size]
        X_val, y_val = X_train[-val_size:], y_train[-val_size:]
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model = HistGradientBoostingRegressor(max_depth=3, max_iter=200, l2_regularization=2.0)
        model.fit(X_train, y_train)

    return model.predict(X_test)


def run_experiment_2(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        raw_df = load_round(round_files[i], round_files[i + 1])
        rounds[idx] = add_delta_features(raw_df)

    sample_df = list(rounds.values())[0]
    delta_cols = [c for c in sample_df.columns if "_delta" in c]
    delta_feature_cols = FEATURE_COLUMNS + delta_cols

    results = {}
    all_h, all_base_h = [], []

    print("\n--- Delta / Rate-of-Change Model (XGBoost + Delta1-2) LORO CV ---")
    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx]

        pred_east = fit_predict_delta(train_df, test_df, delta_feature_cols, "target_east_m")
        pred_north = fit_predict_delta(train_df, test_df, delta_feature_cols, "target_north_m")
        pred_up = fit_predict_delta(train_df, test_df, delta_feature_cols, "target_up_m")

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
        results[f"Fold_{test_idx}"] = {
            "n": len(test_df),
            "baseline_mean": base_h.mean(),
            "model_mean": h_err.mean(),
            "baseline_rms": np.sqrt((base_h**2).mean()),
            "model_rms": np.sqrt((h_err**2).mean()),
            "improvement_pct": change
        }
        print(f"  Fold {test_idx}: Baseline={base_h.mean():.3f}m | DeltaModel={h_err.mean():.3f}m ({change:+.1f}%)")

    pooled_h = np.concatenate(all_h)
    pooled_base = np.concatenate(all_base_h)
    pooled_change = 100 * (1 - pooled_h.mean() / pooled_base.mean())

    results["Pooled"] = {
        "baseline_mean": pooled_base.mean(),
        "model_mean": pooled_h.mean(),
        "baseline_rms": np.sqrt((pooled_base**2).mean()),
        "model_rms": np.sqrt((pooled_h**2).mean()),
        "improvement_pct": pooled_change
    }
    print(f"  Pooled: Baseline={pooled_base.mean():.3f}m | DeltaModel={pooled_h.mean():.3f}m ({pooled_change:+.1f}%)")
    return results


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python try_delta_features.py round1_fusion.csv round1_base.csv round2_fusion.csv round2_base.csv round3_fusion.csv round3_base.csv")
        sys.exit(1)
    run_experiment_2(sys.argv[1:])
