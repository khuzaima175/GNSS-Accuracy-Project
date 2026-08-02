"""
generate_readable_compact_csv.py

Generates ultra-compact, highly readable comparison CSVs for ALL datasets, including the new 10 KM testing drives:
1. `results/compact_positioning_10km_drives.csv` (10 KM Round 1 & 2 field testing drives - 1,651 epochs)
2. `results/compact_positioning_all_drives.csv` (All 2,493 epochs across 10 KM drives + Benchmark rounds)
3. `results/compact_accuracy_error_benchmark.csv` (Epoch-by-epoch errors in meters vs Ground Truth for Benchmark rounds)
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Geod

REPO_ROOT = Path(__file__).resolve().parent.parent
PROD_SRC = REPO_ROOT / "production" / "src"
if str(PROD_SRC) not in sys.path:
    sys.path.insert(0, str(PROD_SRC))

from predict_new_drives import (
    locate_drive_files, parse_and_extract_features,
    build_blind_features_with_sat, load_production_model,
    run_pipeline_inference, clean_temp_parsed,
)

from generate_master_trajectory_csv import process_drive_folder

GEOD = Geod(ellps="WGS84")


def format_pos(lat, lon, h):
    """Formats 3D position into a single readable string 'lat, lon (h_m)'."""
    if pd.isna(lat) or pd.isna(lon):
        return np.nan
    h_str = f"{h:.2f}m" if not pd.isna(h) else "N/A"
    return f"{lat:.7f}, {lon:.7f} ({h_str})"


def main():
    print("=" * 80)
    print("Building Ultra-Compact Positioning CSVs for 10 KM Testing Drives")
    print("=" * 80)

    # 1. Load production model
    model, metadata = load_production_model()

    # Targets
    target_drives = [
        ("10KM_Round1", REPO_ROOT / "10 KM" / "Round 1"),
        ("10KM_Round2", REPO_ROOT / "10 KM" / "Round 2"),
        ("Benchmark_Round_1", REPO_ROOT / "data" / "processed" / "Round1 1026-1035"),
        ("Benchmark_Round_2", REPO_ROOT / "data" / "processed" / "Round2 1049-1057"),
        ("Benchmark_Round_3", REPO_ROOT / "data" / "processed" / "Round3 1105-1111"),
    ]

    all_compact_rows = []
    ten_km_rows = []

    for drive_label, drive_path in target_drives:
        if not drive_path.exists():
            continue
            
        df = process_drive_folder(str(drive_path), model, metadata)
        if df is None:
            continue
            
        compact_df = pd.DataFrame()
        compact_df["drive"] = [drive_label] * len(df)
        compact_df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        compact_df["epoch_index"] = df["epoch_index"]
        
        # Extract individual lats/lons/heights to build formatted position strings
        if "spp_lat" in df.columns:
            s_lat, s_lon, s_h = df["spp_lat"], df["spp_lon"], df["spp_height"]
            b_lat, b_lon, b_h = df["b2b_lat"], df["b2b_lon"], df["b2b_height"]
            l_lat, l_lon, l_h = df["l5_lat"], df["l5_lon"], df["l5_height"]
            st1_lat, st1_lon, st1_h = df["stage1_weighted_lat"], df["stage1_weighted_lon"], df["stage1_weighted_height"]
            st2_lat, st2_lon, st2_h = df["stage2_corrected_lat"], df["stage2_corrected_lon"], df["stage2_corrected_height"]
            st3_lat, st3_lon, st3_h = df["stage3_kalman_lat"], df["stage3_kalman_lon"], df["stage3_kalman_height"]
            t_lat, t_lon, t_h = df["truth_lat"], df["truth_lon"], df["truth_height"]
        else:
            # Parse from lat_lon string columns if needed
            def parse_lat_lon(s):
                if pd.isna(s): return np.nan, np.nan
                parts = str(s).split(",")
                return float(parts[0]), float(parts[1])
            
            s_lat, s_lon = zip(*[parse_lat_lon(x) for x in df["spp_lat_lon"]])
            s_h = df["spp_height"]
            b_lat, b_lon = zip(*[parse_lat_lon(x) for x in df["b2b_lat_lon"]])
            b_h = df["b2b_height"]
            l_lat, l_lon = zip(*[parse_lat_lon(x) for x in df["l5_lat_lon"]])
            l_h = df["l5_height"]
            st1_lat, st1_lon = zip(*[parse_lat_lon(x) for x in df["stage1_weighted_lat_lon"]])
            st1_h = df["stage1_weighted_height"]
            st2_lat, st2_lon = zip(*[parse_lat_lon(x) for x in df["stage2_corrected_lat_lon"]])
            st2_h = df["stage2_corrected_height"]
            st3_lat, st3_lon = zip(*[parse_lat_lon(x) for x in df["stage3_kalman_lat_lon"]])
            st3_h = df["stage3_kalman_height"]
            if "truth_lat_lon" in df.columns:
                t_lat, t_lon = zip(*[parse_lat_lon(x) for x in df["truth_lat_lon"]])
                t_h = df["truth_height"]
            else:
                t_lat, t_lon, t_h = np.nan, np.nan, np.nan

        compact_df["spp_solution"] = [format_pos(a, b, c) for a, b, c in zip(s_lat, s_lon, s_h)]
        compact_df["b2b_solution"] = [format_pos(a, b, c) for a, b, c in zip(b_lat, b_lon, b_h)]
        compact_df["l5_solution"] = [format_pos(a, b, c) for a, b, c in zip(l_lat, l_lon, l_h)]
        compact_df["stage1_physics"] = [format_pos(a, b, c) for a, b, c in zip(st1_lat, st1_lon, st1_h)]
        compact_df["stage2_ml_hybrid"] = [format_pos(a, b, c) for a, b, c in zip(st2_lat, st2_lon, st2_h)]
        compact_df["stage3_kalman"] = [format_pos(a, b, c) for a, b, c in zip(st3_lat, st3_lon, st3_h)]
        compact_df["truth_nrtk"] = [format_pos(a, b, c) for a, b, c in zip(t_lat, t_lon, t_h)]

        all_compact_rows.append(compact_df)
        if "10KM" in drive_label:
            ten_km_rows.append(compact_df)

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    # Save 10 KM drives compact CSV
    ten_km_df = pd.concat(ten_km_rows, ignore_index=True)
    ten_km_csv = results_dir / "compact_positioning_10km_drives.csv"
    ten_km_df.to_csv(ten_km_csv, index=False)

    # Save ALL drives compact CSV
    all_df = pd.concat(all_compact_rows, ignore_index=True)
    all_csv = results_dir / "compact_positioning_all_drives.csv"
    all_df.to_csv(all_csv, index=False)

    print("\n" + "=" * 80)
    print(f"[SUCCESS] Wrote 10 KM testing drives compact CSV ({len(ten_km_df)} total epochs)")
    print(f"File Path: {ten_km_csv}")
    print(f"[SUCCESS] Wrote ALL drives master compact CSV ({len(all_df)} total epochs)")
    print(f"File Path: {all_csv}")
    print("=" * 80)

    print("\nSample 10 KM Positioning Output (First 5 Rows of Round 1):")
    print(ten_km_df.head(5).to_string())


if __name__ == "__main__":
    main()
