"""
production/run_pipeline.py

Master Entry Point for the Production GNSS Multi-Stream Fusion & Trajectory Pipeline.

Usage:
    python production/run_pipeline.py <drive_folder_or_root>

Processes any raw or clean GNSS drive folder end-to-end:
  1. Auto-discovers SPP, B2B, and L5 log files.
  2. Parses raw NMEA / BESTXYZA / GGA formats into clean dataframes.
  3. Extracts satellite quality features (SNR, PDOP, VDOP) and kinematic dynamics.
  4. Computes Stage 1 Inverse-Variance Physics Baseline (weighted_lat, weighted_lon, weighted_height).
  5. Applies Stage 2 Pre-Trained ML Height Correction (stage2_up.joblib).
  6. Applies Stage 3 6-State Constant-Velocity Kalman Filtering (kalman_lat, kalman_lon, kalman_height).
  7. Outputs final trajectory: <drive_folder>/final_corrected_trajectory.csv
"""

import os
import sys
from pathlib import Path

# Ensure production/src is in sys.path
PROD_DIR = Path(__file__).resolve().parent
SRC_DIR = PROD_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

# Import main inference entry points
from run_grand_master_pipeline import execute_grand_master_pipeline
from predict_new_drives import main as predict_main

if __name__ == "__main__":
    print("========================================================================")
    print("      GNSS MULTI-STREAM GRAND MASTER FUSION & TRACKING PIPELINE (v2.0)  ")
    print("========================================================================")
    if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
        execute_grand_master_pipeline(sys.argv[1])
    else:
        predict_main()

