"""
audit_baseline_metrics.py

Audits the exact calculation of Stage 1 Physics Baseline metrics across Rounds 1, 2, and 3
to reconcile any discrepancy between 1.265m RMS vs 1.262m RMS and 0.850m Mean.
"""

import numpy as np
import pandas as pd

r1 = pd.read_csv("data/processed/Round1 1026-1035/round1_baseline_error.csv")
r2 = pd.read_csv("data/processed/Round2 1049-1057/round2_baseline_error.csv")
r3 = pd.read_csv("data/processed/Round3 1105-1111/round3_baseline_error.csv")

print("--- ROW COUNTS ---")
print(f"Round 1: {len(r1)} rows")
print(f"Round 2: {len(r2)} rows")
print(f"Round 3: {len(r3)} rows")
print(f"Total Combined: {len(r1) + len(r2) + len(r3)} rows")

# Check NaNs
for name, df in [("Round 1", r1), ("Round 2", r2), ("Round 3", r3)]:
    nan_h = df["weighted_horizontal_error_m"].isna().sum()
    nan_v = df["weighted_vertical_error_m"].isna().sum()
    print(f"{name}: NaNs in Horiz={nan_h}, NaNs in Vert={nan_v}")

# Per round metrics
for name, df in [("Round 1", r1), ("Round 2", r2), ("Round 3", r3)]:
    h = df["weighted_horizontal_error_m"].dropna()
    v = df["weighted_vertical_error_m"].dropna()
    h_mean = h.mean()
    h_rms = np.sqrt((h**2).mean())
    v_mean = v.mean()
    v_rms = np.sqrt((v**2).mean())
    print(f"\n{name} (n={len(h)}):")
    print(f"  Horizontal Mean: {h_mean:.6f} m, RMS: {h_rms:.6f} m")
    print(f"  Vertical   Mean: {v_mean:.6f} m, RMS: {v_rms:.6f} m")

# Load ML fusion datasets (which drop the first 2 diff NaNs per round)
from train_fusion_model import load_round

r1_ml = load_round("data/processed/Round1 1026-1035/round1_fusion_dataset.csv", "data/processed/Round1 1026-1035/round1_baseline_error.csv")
r2_ml = load_round("data/processed/Round2 1049-1057/round2_fusion_dataset.csv", "data/processed/Round2 1049-1057/round2_baseline_error.csv")
r3_ml = load_round("data/processed/Round3 1105-1111/round3_fusion_dataset.csv", "data/processed/Round3 1105-1111/round3_baseline_error.csv")

pooled_ml = pd.concat([r1_ml, r2_ml, r3_ml], ignore_index=True)
print("\n--- EXACT 842 FEATURE-COMPLETE ML DATASET ROWS ---")
print(f"Total ML Rows: {len(pooled_ml)} (Round 1: {len(r1_ml)}, Round 2: {len(r2_ml)}, Round 3: {len(r3_ml)})")
print(f"842-Row Horizontal Mean: {pooled_ml['weighted_horizontal_error_m'].mean():.6f} m")
print(f"842-Row Horizontal RMS:  {np.sqrt((pooled_ml['weighted_horizontal_error_m']**2).mean()):.6f} m")
print(f"842-Row Vertical Mean:   {pooled_ml['weighted_vertical_error_m'].mean():.6f} m")
print(f"842-Row Vertical RMS:    {np.sqrt((pooled_ml['weighted_vertical_error_m']**2).mean()):.6f} m")

