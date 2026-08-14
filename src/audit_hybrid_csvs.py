"""
audit_hybrid_csvs.py

Inspects the existing pre-computed round1_hybrid_error.csv, round2_hybrid_error.csv,
and round3_hybrid_error.csv files to see their exact vertical mean and RMS metrics.
"""

import numpy as np
import pandas as pd

r1 = pd.read_csv("data/processed/Round1 1026-1035/round1_hybrid_error.csv")
r2 = pd.read_csv("data/processed/Round2 1049-1057/round2_hybrid_error.csv")
r3 = pd.read_csv("data/processed/Round3 1105-1111/round3_hybrid_error.csv")

print("--- HYBRID CSV VERTICAL METRICS ---")
for name, df in [("Round 1", r1), ("Round 2", r2), ("Round 3", r3)]:
    v = df["hybrid_vertical_error_m"].dropna()
    print(f"{name} (n={len(v)}): Mean={v.mean():.4f} m, RMS={np.sqrt((v**2).mean()):.4f} m")

pooled_v = pd.concat([r1["hybrid_vertical_error_m"], r2["hybrid_vertical_error_m"], r3["hybrid_vertical_error_m"]]).dropna()
pooled_h = pd.concat([r1["hybrid_horizontal_error_m"], r2["hybrid_horizontal_error_m"], r3["hybrid_horizontal_error_m"]]).dropna()
pooled_3d = pd.concat([r1["hybrid_3d_error_m"], r2["hybrid_3d_error_m"], r3["hybrid_3d_error_m"]]).dropna()

print("\n--- POOLED HYBRID ERROR METRICS (n={}) ---".format(len(pooled_v)))
print(f"Pooled Horizontal Mean: {pooled_h.mean():.6f} m, RMS: {np.sqrt((pooled_h**2).mean()):.6f} m")
print(f"Pooled Vertical   Mean: {pooled_v.mean():.6f} m, RMS: {np.sqrt((pooled_v**2).mean()):.6f} m")
print(f"Pooled 3D         Mean: {pooled_3d.mean():.6f} m, RMS: {np.sqrt((pooled_3d**2).mean()):.6f} m")
