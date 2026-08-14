"""
audit_lightgbm_vertical_rms.py

Audits the exact LightGBM LODO-CV run and models/production_v1/stage2_up.joblib
to determine the exact, true Vertical RMS (1.260m vs 0.812m) and trace where 0.812m came from.
"""

import numpy as np
import pandas as pd
import joblib

from train_fusion_model import load_round, FEATURE_COLUMNS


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

# 1. Evaluate LightGBM under exact LODO-CV
print("=" * 80)
print(" 1. EXACT LIGHTGBM LODO-CV EVALUATION (Out-of-Fold)")
print("=" * 80)
try:
    from lightgbm import LGBMRegressor
    have_lgbm = True
except ImportError:
    have_lgbm = False
    print("LightGBM not found!")

if have_lgbm:
    lgb_params = {
        "n_estimators": 50,
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.05,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1
    }

    fold_errors = {}
    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx].copy()

        model_u = LGBMRegressor(**lgb_params)
        model_u.fit(train_df[FEATURE_COLUMNS], train_df["target_up_m"])
        pred_u = model_u.predict(test_df[FEATURE_COLUMNS])

        corr_h = test_df["weighted_height"].to_numpy() + pred_u
        v_err = np.abs(corr_h - test_df["truth_height"].to_numpy())
        base_v = test_df["weighted_vertical_error_m"].to_numpy()

        fold_errors[f"Round {test_idx}"] = v_err
        print(f"Round {test_idx} (n={len(test_df)}):")
        print(f"  Stage 1 Baseline Vert: Mean = {base_v.mean():.4f} m, RMS = {np.sqrt((base_v**2).mean()):.4f} m")
        print(f"  LightGBM LODO-CV Vert: Mean = {v_err.mean():.4f} m, RMS = {np.sqrt((v_err**2).mean()):.4f} m")

    pooled_v = np.concatenate([fold_errors[k] for k in fold_errors])
    print("\n--- POOLED LODO-CV (ALL 3 ROUNDS, n=842) ---")
    print(f"Pooled LightGBM Vert Mean: {pooled_v.mean():.6f} m")
    print(f"Pooled LightGBM Vert RMS:  {np.sqrt((pooled_v**2).mean()):.6f} m")

    # Pooled across Round 1 and Round 2 only
    pooled_r12 = np.concatenate([fold_errors["Round 1"], fold_errors["Round 2"]])
    print(f"\nPooled Clear-Sky (Round 1 + Round 2 only, n={len(pooled_r12)}):")
    print(f"  Clear-Sky Vert Mean: {pooled_r12.mean():.6f} m")
    print(f"  Clear-Sky Vert RMS:  {np.sqrt((pooled_r12**2).mean()):.6f} m")

# 2. In-sample evaluation using models/production_v1/stage2_up.joblib (trained on all 842)
print("\n" + "=" * 80)
print(" 2. IN-SAMPLE EVALUATION OF PRODUCTION MODEL (models/production_v1/stage2_up.joblib)")
print("=" * 80)
prod_model = joblib.load("models/production_v1/stage2_up.joblib")
full_df = pd.concat([rounds[i] for i in rounds], ignore_index=True)
pred_prod = prod_model.predict(full_df[FEATURE_COLUMNS])

corr_prod = full_df["weighted_height"].to_numpy() + pred_prod
v_err_prod = np.abs(corr_prod - full_df["truth_height"].to_numpy())

print(f"Production Model In-Sample Vert Mean: {v_err_prod.mean():.6f} m")
print(f"Production Model In-Sample Vert RMS:  {np.sqrt((v_err_prod**2).mean()):.6f} m")
