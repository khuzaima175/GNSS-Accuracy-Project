"""
train_invariant_lightgbm.py

Architectural Fix: Trains LightGBM ONLY on Translation-Invariant Features.
Completely eliminates all absolute coordinates (spp_lat, spp_lon, spp_height, b2b_height, etc.)
so that the model is mathematically immune to geographic or elevation domain shifts!
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from train_fusion_model import load_round

INVARIANT_FEATURE_COLUMNS = [
    # Inter-stream spatial & vertical deltas
    "d_spp_b2b_m", "d_spp_l5_m", "d_b2b_l5_m",
    "dv_spp_b2b_m", "dv_spp_l5_m", "dv_b2b_l5_m",
    # Kinematics
    "speed_mps", "acceleration_mps2", "heading_deg", "heading_rate_dps",
    # Receiver satellite geometry & quality
    "spp_fix_quality", "spp_num_sats", "spp_hdop",
    "snr_mean", "snr_std", "snr_max",
    "num_low_elev_sats", "num_high_snr_sats",
    "pdop", "vdop",
]

lgb_params = {
    "n_estimators": 60,
    "max_depth": 3,
    "num_leaves": 7,
    "learning_rate": 0.04,
    "min_child_samples": 15,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1
}

def run_invariant_lightgbm():
    files = [
        "data/processed/Round1 1026-1035/round1_fusion_dataset.csv",
        "data/processed/Round1 1026-1035/round1_baseline_error.csv",
        "data/processed/Round2 1049-1057/round2_fusion_dataset.csv",
        "data/processed/Round2 1049-1057/round2_baseline_error.csv",
        "data/processed/Round3 1105-1111/round3_fusion_dataset.csv",
        "data/processed/Round3 1105-1111/round3_baseline_error.csv"
    ]

    rounds = {}
    for i in range(0, len(files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(files[i], files[i + 1])

    print("=" * 80)
    print(" 🛡️ TRANSLATION-INVARIANT LIGHTGBM LODO-CV BENCHMARK")
    print("=" * 80)

    fold_errors = {}
    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx].copy()

        model_u = LGBMRegressor(**lgb_params)
        model_u.fit(train_df[INVARIANT_FEATURE_COLUMNS], train_df["target_up_m"])
        pred_u = model_u.predict(test_df[INVARIANT_FEATURE_COLUMNS])

        corr_h = test_df["weighted_height"].to_numpy() + pred_u
        v_err = np.abs(corr_h - test_df["truth_height"].to_numpy())
        base_v = test_df["weighted_vertical_error_m"].to_numpy()

        fold_errors[f"Round {test_idx}"] = v_err
        print(f"Round {test_idx} (n={len(test_df)}):")
        print(f"  Stage 1 Baseline Vert: Mean = {base_v.mean():.4f} m, RMS = {np.sqrt((base_v**2).mean()):.4f} m")
        print(f"  Invariant LGBM Vert  : Mean = {v_err.mean():.4f} m, RMS = {np.sqrt((v_err**2).mean()):.4f} m")

    pooled_v = np.concatenate([fold_errors[k] for k in fold_errors])
    print("\n--- POOLED TRANSLATION-INVARIANT RESULTS (n=842) ---")
    print(f"Pooled Vertical Mean : {pooled_v.mean():.4f} m")
    print(f"Pooled Vertical RMS  : {np.sqrt((pooled_v**2).mean()):.4f} m")

    # Now check predictions on 10 KM Drives
    print("\n--- 10 KM FIELD TEST PREDICTIONS (IMMUNE TO ELEVATION SHIFT) ---")
    k1 = pd.read_csv("10 KM/Round 1/10km_aligned_fusion_dataset.csv")
    k2 = pd.read_csv("10 KM/Round 2/10km_aligned_fusion_dataset.csv")

    # Train final invariant model on all 842 rows
    full_train = pd.concat([rounds[i] for i in rounds], ignore_index=True)
    prod_model_inv = LGBMRegressor(**lgb_params)
    prod_model_inv.fit(full_train[INVARIANT_FEATURE_COLUMNS], full_train["target_up_m"])

    k1_pred = prod_model_inv.predict(k1[INVARIANT_FEATURE_COLUMNS].fillna(0.0))
    k2_pred = prod_model_inv.predict(k2[INVARIANT_FEATURE_COLUMNS].fillna(0.0))

    print(f"10KM Round 1 Dynamic Range: min={k1_pred.min():.3f}m, mean={k1_pred.mean():.3f}m, max={k1_pred.max():.3f}m, std={k1_pred.std():.3f}m")
    print(f"10KM Round 2 Dynamic Range: min={k2_pred.min():.3f}m, mean={k2_pred.mean():.3f}m, max={k2_pred.max():.3f}m, std={k2_pred.std():.3f}m")


if __name__ == "__main__":
    run_invariant_lightgbm()

