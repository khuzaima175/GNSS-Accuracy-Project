"""
generate_master_trajectory_csv.py

Generates a clean, compact CSV trajectory comparison table combining Latitude and Longitude
into single "lat_lon" columns for easy side-by-side comparison across all streams and stages:
  - SPP
  - PPP-B2B
  - L5
  - Stage 1 (Physics Inverse-Variance Baseline)
  - Stage 2 (XGBoost ML Hybrid Solution)
  - Stage 3 (6-State Kalman Filtered Smooth Trajectory)
  - Ground Truth (NRTK Standard Reference, where available)

Outputs:
  - results/all_epochs_master_trajectory.csv (Combined master CSV across all epochs)
  - <drive_folder>/comparison_trajectory.csv (Per-drive CSV)
"""

import os
import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd

# Add production/src to sys.path to load prediction modules
REPO_ROOT = Path(__file__).resolve().parent.parent
PROD_SRC = REPO_ROOT / "production" / "src"
if str(PROD_SRC) not in sys.path:
    sys.path.insert(0, str(PROD_SRC))

from predict_new_drives import (
    locate_drive_files, parse_and_extract_features,
    build_blind_features_with_sat, load_production_model,
    run_pipeline_inference, clean_temp_parsed,
)


def format_lat_lon(lat, lon):
    """Combines lat and lon into a formatted string 'lat, lon' or NaN if missing."""
    if pd.isna(lat) or pd.isna(lon):
        return np.nan
    return f"{lat:.8f}, {lon:.8f}"


def format_lat_lon_series(lat_series, lon_series):
    return [
        format_lat_lon(a, b) for a, b in zip(lat_series, lon_series)
    ]


def process_benchmark_round(round_dir, round_num):
    """Processes benchmark data/processed/RoundX folders with ground truth."""
    hybrid_csv = round_dir / f"round{round_num}_hybrid_error.csv"
    kalman_csv = round_dir / f"round{round_num}_kalman_adaptive_error.csv"
    
    if not hybrid_csv.exists():
        return None

    df = pd.read_csv(hybrid_csv, parse_dates=["timestamp_utc"])
    
    if kalman_csv.exists():
        dk = pd.read_csv(
            kalman_csv,
            parse_dates=["timestamp_utc"],
            usecols=["timestamp_utc", "kalman_adaptive_lat", "kalman_adaptive_lon", "kalman_adaptive_height"],
        )
        df = df.merge(dk, on="timestamp_utc", how="left")
    
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    
    out = pd.DataFrame()
    out["drive_name"] = [f"Benchmark_Round_{round_num}"] * len(df)
    out["timestamp_utc"] = df["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    out["epoch_index"] = np.arange(1, len(df) + 1)
    
    # SPP
    out["spp_lat_lon"] = format_lat_lon_series(df["spp_lat"], df["spp_lon"])
    out["spp_height"] = df["spp_height"]

    # B2B
    out["b2b_lat_lon"] = format_lat_lon_series(df["b2b_lat"], df["b2b_lon"])
    out["b2b_height"] = df["b2b_height"]

    # L5
    out["l5_lat_lon"] = format_lat_lon_series(df["l5_lat"], df["l5_lon"])
    out["l5_height"] = df["l5_height"]

    # Stage 1 Physics Baseline
    out["stage1_weighted_lat_lon"] = format_lat_lon_series(df["weighted_lat"], df["weighted_lon"])
    out["stage1_weighted_height"] = df["weighted_height"]

    # Stage 2 ML Hybrid
    out["stage2_corrected_lat_lon"] = format_lat_lon_series(df["final_lat"], df["final_lon"])
    out["stage2_corrected_height"] = df["final_height"]

    # Stage 3 Kalman Filter
    k_lat = df["kalman_adaptive_lat"] if "kalman_adaptive_lat" in df.columns else df["final_lat"]
    k_lon = df["kalman_adaptive_lon"] if "kalman_adaptive_lon" in df.columns else df["final_lon"]
    k_h = df["kalman_adaptive_height"] if "kalman_adaptive_height" in df.columns else df["final_height"]
    
    out["stage3_kalman_lat_lon"] = format_lat_lon_series(k_lat, k_lon)
    out["stage3_kalman_height"] = k_h

    # Ground Truth
    out["truth_lat_lon"] = format_lat_lon_series(df["truth_lat"], df["truth_lon"])
    out["truth_height"] = df["truth_height"]
    
    out_csv = round_dir / "comparison_trajectory.csv"
    out.to_csv(out_csv, index=False)
    print(f"  [SAVED] Benchmark Round {round_num}: {len(out)} epochs -> {out_csv}")
    return out


def process_drive_folder(drive_dir, model, metadata):
    drive_path = Path(drive_dir)
    # Check if this is a benchmark round folder with pre-computed error files
    for r in [1, 2, 3]:
        if f"Round{r}" in drive_path.name:
            return process_benchmark_round(drive_path, r)

    spp_file, b2b_file, l5_file = locate_drive_files(drive_dir)
    if not (spp_file and b2b_file and l5_file):
        print(f"  [SKIP] Folder missing complete SPP/B2B/L5 files: {drive_dir}")
        return None

    # Parse and extract satellite features
    spp_csv, b2b_csv, l5_csv, sat_csv = parse_and_extract_features(drive_dir, spp_file, b2b_file, l5_file)
    
    # Align streams and build Stage 1 Baseline
    blind_df = build_blind_features_with_sat(spp_csv, b2b_csv, l5_csv, sat_csv)
    
    # Apply Stage 2 ML Height model & Stage 3 Kalman filter
    pred_df = run_pipeline_inference(blind_df, model, metadata)
    
    # Clean temporary files
    clean_temp_parsed(drive_dir)
    
    drive_name = drive_path.name
    if drive_name == "Round 1":
        drive_label = "10KM_Round1"
    elif drive_name == "Round 2":
        drive_label = "10KM_Round2"
    else:
        drive_label = drive_name

    out = pd.DataFrame()
    out["drive_name"] = [drive_label] * len(pred_df)
    out["timestamp_utc"] = pd.to_datetime(pred_df["timestamp_utc"]).dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
    out["epoch_index"] = np.arange(1, len(pred_df) + 1)
    
    # Raw streams
    out["spp_lat_lon"] = format_lat_lon_series(pred_df["spp_lat"], pred_df["spp_lon"])
    out["spp_height"] = pred_df["spp_height"]

    out["b2b_lat_lon"] = format_lat_lon_series(pred_df["b2b_lat"], pred_df["b2b_lon"])
    out["b2b_height"] = pred_df["b2b_height"]

    out["l5_lat_lon"] = format_lat_lon_series(pred_df["l5_lat"], pred_df["l5_lon"])
    out["l5_height"] = pred_df["l5_height"]

    # Stage 1 Physics Baseline
    out["stage1_weighted_lat_lon"] = format_lat_lon_series(pred_df["weighted_lat"], pred_df["weighted_lon"])
    out["stage1_weighted_height"] = pred_df["weighted_height"]

    # Stage 2 XGBoost ML Hybrid
    out["stage2_corrected_lat_lon"] = format_lat_lon_series(pred_df["corrected_lat"], pred_df["corrected_lon"])
    out["stage2_corrected_height"] = pred_df["corrected_height"]

    # Stage 3 Kalman Filter
    out["stage3_kalman_lat_lon"] = format_lat_lon_series(pred_df["kalman_lat"], pred_df["kalman_lon"])
    out["stage3_kalman_height"] = pred_df["kalman_height"]

    # Ground truth (NaN for raw drives without NRTK)
    out["truth_lat_lon"] = np.nan
    out["truth_height"] = np.nan

    # Save per-drive CSV
    out_csv = os.path.join(drive_dir, "comparison_trajectory.csv")
    out.to_csv(out_csv, index=False)
    print(f"  [SAVED] {len(out)} epochs -> {out_csv}")
    
    return out


def main():
    print("=" * 80)
    print("Generating Master Trajectory Comparison CSV (Combined Lat/Lon)")
    print("=" * 80)

    # 1. Load production model
    model, metadata = load_production_model()

    # 2. Search drive targets: Put benchmark rounds with Ground Truth FIRST
    search_paths = []
    
    # Benchmark rounds in data/processed (HAS Ground Truth)
    processed_dir = REPO_ROOT / "data" / "processed"
    if processed_dir.exists():
        for r_dir in sorted(processed_dir.glob("Round*")):
            if r_dir.is_dir():
                search_paths.append(r_dir)

    # Raw drives in 10 KM (Blind test drives without Ground Truth)
    for raw_path in [REPO_ROOT / "10 KM" / "Round 1", REPO_ROOT / "10 KM" / "Round 2"]:
        if raw_path.exists():
            search_paths.append(raw_path)

    drive_dfs = []
    seen = set()
    for path in search_paths:
        str_p = str(path.resolve())
        if str_p in seen or not path.exists():
            continue
        seen.add(str_p)
        df = process_drive_folder(str_p, model, metadata)
        if df is not None:
            drive_dfs.append(df)

    if not drive_dfs:
        print("[ERROR] No drives successfully processed.")
        sys.exit(1)

    # Combine all epochs across all drives
    master_df = pd.concat(drive_dfs, ignore_index=True)

    # Save master CSV in results/
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    master_csv = results_dir / "all_epochs_master_trajectory.csv"
    benchmark_csv = results_dir / "benchmark_ground_truth_comparison.csv"
    
    compact_cols = [
        "drive_name", "timestamp_utc", "epoch_index",
        "spp_lat_lon", "spp_height",
        "b2b_lat_lon", "b2b_height",
        "l5_lat_lon", "l5_height",
        "stage1_weighted_lat_lon", "stage1_weighted_height",
        "stage2_corrected_lat_lon", "stage2_corrected_height",
        "stage3_kalman_lat_lon", "stage3_kalman_height",
        "truth_lat_lon", "truth_height"
    ]
    
    compact_df = master_df[compact_cols]
    compact_df.to_csv(master_csv, index=False)
    
    # Also save benchmark-only CSV (where truth_lat_lon is 100% populated)
    benchmark_df = compact_df[compact_df["truth_lat_lon"].notna()].reset_index(drop=True)
    benchmark_df.to_csv(benchmark_csv, index=False)
    
    print("\n" + "=" * 80)
    print(f"[SUCCESS] Wrote master trajectory comparison CSV ({len(compact_df)} total epochs)")
    print(f"File Path: {master_csv}")
    print(f"[SUCCESS] Wrote benchmark-only comparison CSV ({len(benchmark_df)} ground-truth epochs)")
    print(f"File Path: {benchmark_csv}")
    print("=" * 80)
    print("\nSample Output (First 5 Benchmark Rows with Ground Truth):")
    print(benchmark_df.head(5).to_string())


if __name__ == "__main__":
    main()
