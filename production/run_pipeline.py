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
  5. Optionally applies experimental Stage 2 ML Height Correction (--enable-experimental-ml).
  6. Applies Stage 3 6-State Constant-Velocity Kalman Filtering (kalman_lat, kalman_lon, kalman_height).
  7. Outputs final trajectory: <drive_folder>/final_corrected_trajectory.csv
"""

import os
import sys
import argparse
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
from predict_new_drives import process_drive_folder

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master Entry Point for Production GNSS Multi-Stream Pipeline")
    parser.add_argument("target", nargs="?", default="10 KM/Round 1", help="Path to drive folder or aligned CSV")
    parser.add_argument("-o", "--output", help="Optional output CSV path", default=None)
    parser.add_argument("--accel_noise", help="Process noise acceleration std (m/s^2)", type=float, default=2.0)
    parser.add_argument("--enable-experimental-ml", action="store_true", default=False,
                        help="Enable experimental Stage 2 ML vertical residual model (Research/Evaluation only)")
    args = parser.parse_args()

    print("========================================================================")
    print("      GNSS MULTI-STREAM GRAND MASTER FUSION & TRACKING PIPELINE (v2.0)  ")
    print("========================================================================")
    if args.target.endswith(".csv"):
        execute_grand_master_pipeline(args.target, output_csv=args.output, accel_noise_std=args.accel_noise,
                                      enable_experimental_ml=args.enable_experimental_ml)
    else:
        process_drive_folder(args.target, enable_experimental_ml=args.enable_experimental_ml)

