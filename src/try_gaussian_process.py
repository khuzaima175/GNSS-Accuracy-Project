"""
try_gaussian_process.py

Experiment 4: Gaussian Process Regression (GPR)
Tests GPR with RBF + WhiteNoise kernel to model non-linear spatial/signal correlation
and provide calibrated uncertainty bounds (95% CI: mean +/- 2*std).

STRICT SAFETY RULE:
Evaluates both Full features (20+) and Reduced physical features (6) to prevent
GPR kernel hyperparameter overfitting on small datasets (~560 rows).
"""

import sys
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from pyproj import Geod

from train_fusion_model import load_round, FEATURE_COLUMNS, local_enu_to_latlon

GEOD = Geod(ellps="WGS84")

REDUCED_FEATURE_COLS = [
    "pdop", "snr_mean", "snr_std",
    "d_spp_b2b_m", "d_spp_l5_m", "speed_mps"
]


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def fit_predict_gpr(train_df, test_df, feature_cols, target_col):
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols].fillna(0).to_numpy())
    y_tr = train_df[target_col].to_numpy()
    X_te = scaler.transform(test_df[feature_cols].fillna(0).to_numpy())

    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-3, 1e2))
    gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, n_restarts_optimizer=2, random_state=42)
    gpr.fit(X_tr, y_tr)

    mean, std = gpr.predict(X_te, return_std=True)
    return mean, std, gpr


def run_experiment_4(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    results = {}
    
    for mode_name, feature_cols in [("Reduced_6_Features", REDUCED_FEATURE_COLS), ("Full_All_Features", FEATURE_COLUMNS)]:
        print(f"\n--- GPR Model ({mode_name}) LORO CV ---")
        all_h, all_base_h = [], []

        for test_idx in sorted(rounds.keys()):
            train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
            test_df = rounds[test_idx]

            e_mean, e_std, _ = fit_predict_gpr(train_df, test_df, feature_cols, "target_east_m")
            n_mean, n_std, _ = fit_predict_gpr(train_df, test_df, feature_cols, "target_north_m")
            u_mean, u_std, _ = fit_predict_gpr(train_df, test_df, feature_cols, "target_up_m")

            corr_lat, corr_lon, _ = local_enu_to_latlon(
                e_mean, n_mean, u_mean,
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
            avg_uncertainty = np.sqrt(e_std**2 + n_std**2).mean()
            print(f"  Fold {test_idx}: Baseline={base_h.mean():.3f}m | GPR={h_err.mean():.3f}m ({change:+.1f}%) | Avg 1-Sigma={avg_uncertainty:.3f}m")

            if mode_name not in results:
                results[mode_name] = {}
            results[mode_name][f"Fold_{test_idx}"] = {
                "n": len(test_df),
                "baseline_mean": base_h.mean(),
                "model_mean": h_err.mean(),
                "baseline_rms": np.sqrt((base_h**2).mean()),
                "model_rms": np.sqrt((h_err**2).mean()),
                "improvement_pct": change,
                "avg_uncertainty": avg_uncertainty
            }

        pooled_h = np.concatenate(all_h)
        pooled_base = np.concatenate(all_base_h)
        pooled_change = 100 * (1 - pooled_h.mean() / pooled_base.mean())

        results[mode_name]["Pooled"] = {
            "baseline_mean": pooled_base.mean(),
            "model_mean": pooled_h.mean(),
            "baseline_rms": np.sqrt((pooled_base**2).mean()),
            "model_rms": np.sqrt((pooled_h**2).mean()),
            "improvement_pct": pooled_change
        }
        print(f"  Pooled ({mode_name}): Baseline={pooled_base.mean():.3f}m | GPR={pooled_h.mean():.3f}m ({pooled_change:+.1f}%)")

    return results


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python try_gaussian_process.py round1_fusion.csv round1_base.csv round2_fusion.csv round2_base.csv round3_fusion.csv round3_base.csv")
        sys.exit(1)
    run_experiment_4(sys.argv[1:])
