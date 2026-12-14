"""
export_production_model.py

Trains Stage 2 residual correction models (East, North, Up) on all available 3-round benchmark data
and exports serialized binary models (.joblib) along with model_info.json metadata under models/production_v1/.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from pyproj import Geod

# Ensure src path is in sys.path
SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent if (SRC_DIR.parent / "data").exists() else SRC_DIR.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_fusion_model import load_round, make_model, FEATURE_COLUMNS, HAVE_XGB

def main():
    print("=== EXPORTING PRODUCTION MODEL BINARIES ===")
    
    base_dir = PROJECT_DIR / "data" / "processed"
    training_files = [
        base_dir / "Round1 1026-1035" / "round1_fusion_dataset.csv",
        base_dir / "Round1 1026-1035" / "round1_baseline_error.csv",
        base_dir / "Round2 1049-1057" / "round2_fusion_dataset.csv",
        base_dir / "Round2 1049-1057" / "round2_baseline_error.csv",
        base_dir / "Round3 1105-1111" / "round3_fusion_dataset.csv",
        base_dir / "Round3 1105-1111" / "round3_baseline_error.csv",
    ]

    print("Loading all 3 benchmark rounds for training...")
    rounds = {}
    for i in range(0, 6, 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(str(training_files[i]), str(training_files[i + 1]))
    
    train_df = pd.concat(rounds.values(), ignore_index=True)
    print(f"Loaded {len(train_df)} training epochs.")

    out_dir = PROJECT_DIR / "models" / "production_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    
    # Calculate feature bounds for out-of-distribution (OOD) confidence checks
    feature_bounds = {}
    bound_cols = [
        "d_spp_b2b_m", "d_spp_l5_m", "d_b2b_l5_m",
        "dv_spp_b2b_m", "dv_spp_l5_m", "dv_b2b_l5_m",
        "pdop", "vdop", "speed_mps", "heading_rate_dps",
        "spp_height", "b2b_height", "l5_height", "weighted_height"
    ]
    for col in bound_cols:
        if col in train_df.columns:
            vals = train_df[col].dropna().to_numpy()
            if len(vals) > 0:
                feature_bounds[col] = {
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "p01": float(np.percentile(vals, 1)),
                    "p99": float(np.percentile(vals, 99)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals))
                }

    metadata = {
        "model_version": "production_v1",
        "backend": "XGBoost" if HAVE_XGB else "HistGradientBoostingRegressor",
        "num_training_epochs": len(train_df),
        "feature_columns": FEATURE_COLUMNS,
        "primary_target": "target_up_m",
        "status": "EXPERIMENTAL_OPT_IN",
        "scope": "Stage 1 ECEF Physics Baseline + Stage 3 Kalman/RTS Smoother are the default production standard; Stage 2 vertical ML residual model is opt-in via --enable-experimental-ml following the 5-tier statistical audit.",
        "feature_calibration_bounds": feature_bounds,
        "saved_artifacts": {
            "up": "stage2_up.joblib"
        }
    }

    print(f"Training vertical (up) residual model on {len(train_df)} epochs...")
    y_train = train_df["target_up_m"].to_numpy()
    model = make_model()
    if HAVE_XGB:
        val_size = max(20, int(0.15 * len(train_df)))
        model.fit(X_train[:-val_size], y_train[:-val_size],
                  eval_set=[(X_train[-val_size:], y_train[-val_size:])], verbose=False)
    else:
        model.fit(X_train, y_train)
    
    out_dirs = [
        PROJECT_DIR / "production" / "models" / "production_v1",
        PROJECT_DIR / "models" / "production_v1"
    ]
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        art_path = od / "stage2_up.joblib"
        inf_path = od / "model_info.json"
        joblib.dump(model, art_path)
        with open(inf_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved {art_path}")
        print(f"Saved {inf_path}")

    print("\n[SUCCESS] Production v1 vertical model binary and calibration bounds exported successfully.")

if __name__ == "__main__":
    main()
