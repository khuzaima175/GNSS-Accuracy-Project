"""
audit_10km_elevation_shift.py

Audits the elevation distribution and feature values between Benchmark Rounds 1-3
and the 10 KM Field Test Drives to verify whether any model experiences OOD height shift.
"""

import numpy as np
import pandas as pd
import json
import joblib

r1 = pd.read_csv("data/processed/Round1 1026-1035/round1_fusion_dataset.csv")
r2 = pd.read_csv("data/processed/Round2 1049-1057/round2_fusion_dataset.csv")
r3 = pd.read_csv("data/processed/Round3 1105-1111/round3_fusion_dataset.csv")
k1 = pd.read_csv("10 KM/Round 1/10km_aligned_fusion_dataset.csv")
k2 = pd.read_csv("10 KM/Round 2/10km_aligned_fusion_dataset.csv")

print("--- ELEVATION DISTRIBUTIONS (spp_height, b2b_height, l5_height) ---")
for name, df in [("Round 1 (230)", r1), ("Round 2 (368)", r2), ("Round 3 (250)", r3),
                 ("10KM Round 1 (839)", k1), ("10KM Round 2 (812)", k2)]:
    print(f"\n{name}:")
    for col in ["spp_height", "b2b_height", "l5_height"]:
        if col in df.columns:
            arr = df[col].dropna()
            print(f"  {col:12s}: min={arr.min():.2f}m, mean={arr.mean():.2f}m, max={arr.max():.2f}m, std={arr.std():.2f}m")

# Check production model feature schema
with open("models/production_v1/model_info.json") as f:
    minfo = json.load(f)

print("\n--- PRODUCTION MODEL FEATURE SCHEMA (models/production_v1/model_info.json) ---")
print("Features used by Stage 2 Up:", minfo.get("feature_columns"))
print("Is absolute height in feature columns?", any("height" in c.lower() and not c.startswith("dv_") for c in minfo.get("feature_columns", [])))
print("Differential height features:", [c for c in minfo.get("feature_columns", []) if "dv_" in c or "height" in c.lower()])

# Check predictions on 10KM Round 1 & Round 2
model_up = joblib.load("models/production_v1/stage2_up.joblib")
feat_cols = minfo["feature_columns"]

k1_feat = k1[feat_cols].fillna(0.0)
k2_feat = k2[feat_cols].fillna(0.0)

k1_pred = model_up.predict(k1_feat)
k2_pred = model_up.predict(k2_feat)

print("\n--- 10KM STAGE 2 PREDICTIONS ---")
print(f"10KM Round 1 Predictions: min={k1_pred.min():.3f}m, mean={k1_pred.mean():.3f}m, max={k1_pred.max():.3f}m, std={k1_pred.std():.3f}m")
print(f"10KM Round 2 Predictions: min={k2_pred.min():.3f}m, mean={k2_pred.mean():.3f}m, max={k2_pred.max():.3f}m, std={k2_pred.std():.3f}m")
