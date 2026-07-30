"""
predict_new_drives.py

Automates parsing, satellite feature extraction, synchronization, and final
pipeline inference (Stage 1 Baseline + Stage 2 ML Correction) on newly acquired
unlabeled GNSS testing drives (e.g. 10 KM / 20 KM rounds).

Outputs a clean CSV trajectory:
  <drive_folder>/final_corrected_trajectory.csv
containing:
  - timestamp_utc
  - spp_lat, spp_lon, spp_height (Reference SPP)
  - weighted_lat, weighted_lon, weighted_height (Stage 1 Physics Baseline)
  - corrected_lat, corrected_lon, corrected_height (Stage 2 ML Corrected)
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from pyproj import Geod

# Import pipeline dependencies
from parse_gnss_log import parse_file
from extract_satellite_features import extract_satellite_features
from train_fusion_model import (
    load_round, make_model, FEATURE_COLUMNS, HAVE_XGB,
    latlon_to_local_enu, local_enu_to_latlon,
)
from build_baseline_estimate import (
    load_full_source, nearest_merge, epoch_variance,
    geodetic_to_ecef, ecef_to_geodetic,
    FALLBACK_STD_M, SPP_FIXED_STD_M,
)

GEOD = Geod(ellps="WGS84")


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def bearing_deg(lat1, lon1, lat2, lon2):
    fwd_az, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    return (fwd_az + 360) % 360


def locate_drive_files(folder_path):
    """Finds SPP, B2B, and L5 files in the folder."""
    files = glob.glob(os.path.join(folder_path, "*"))
    spp_file, b2b_file, l5_file = None, None, None
    
    for f in files:
        name = os.path.basename(f).lower()
        if "spp" in name:
            spp_file = f
        elif "b2b" in name:
            b2b_file = f
        elif "l5" in name:
            l5_file = f
            
    return spp_file, b2b_file, l5_file


def parse_and_extract_features(folder_path, spp_file, b2b_file, l5_file):
    """Parses raw files to temporary CSVs and extracts satellite features."""
    temp_dir = os.path.join(folder_path, "temp_parsed")
    os.makedirs(temp_dir, exist_ok=True)
    
    spp_csv = os.path.join(temp_dir, "spp.csv")
    b2b_csv = os.path.join(temp_dir, "b2b.csv")
    l5_csv = os.path.join(temp_dir, "l5.csv")
    sat_csv = os.path.join(temp_dir, "sat_features.csv")
    
    print(f"  Parsing SPP -> {spp_csv}...")
    df, fmt = parse_file(spp_file)
    if df is not None: df.to_csv(spp_csv, index=False)
    
    print(f"  Parsing B2B -> {b2b_csv}...")
    df, fmt = parse_file(b2b_file)
    if df is not None: df.to_csv(b2b_csv, index=False)
    
    print(f"  Parsing L5 -> {l5_csv}...")
    df, fmt = parse_file(l5_file)
    if df is not None: df.to_csv(l5_csv, index=False)
    
    print(f"  Extracting satellite features -> {sat_csv}...")
    try:
        extract_satellite_features(spp_file, sat_csv)
    except Exception as e:
        print(f"  [INFO] No satellite GSV/GSA data extracted: {e}. Fallback defaults will be used.")
    
    return spp_csv, b2b_csv, l5_csv, sat_csv


def load_full_source_for_prediction(path, prefix):
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    keep = ["timestamp_utc", "lat", "lon"]
    for col in ["height", "fix_quality", "std_x", "std_y", "std_z",
                "ecef_x", "ecef_y", "ecef_z", "num_sats", "hdop"]:
        if col in df.columns:
            keep.append(col)

    df = df[keep].copy()
    rename_map = {c: f"{prefix}_{c}" for c in keep if c != "timestamp_utc"}
    return df.rename(columns=rename_map)


def build_blind_features_with_sat(spp_csv, b2b_csv, l5_csv, sat_csv, tolerance_seconds=1.0):
    spp = load_full_source_for_prediction(spp_csv, "spp")
    b2b = load_full_source_for_prediction(b2b_csv, "b2b")
    l5 = load_full_source_for_prediction(l5_csv, "l5")
    
    if not os.path.exists(sat_csv) or os.path.getsize(sat_csv) < 10:
        print("  [WARN] Raw SPP log lacks NMEA GSV/GSA sentences. Imputing default satellite features for compatibility.")
        sat = pd.DataFrame({
            "timestamp_utc": spp["timestamp_utc"],
            "snr_mean": 38.0,
            "snr_std": 4.0,
            "snr_max": 45.0,
            "num_low_elev_sats": 0,
            "num_high_snr_sats": 8,
            "pdop": 1.2,
            "vdop": 0.8
        })
    else:
        sat = pd.read_csv(sat_csv, parse_dates=["timestamp_utc"])
        sat = sat.sort_values("timestamp_utc").reset_index(drop=True)

    merged = nearest_merge(spp, b2b, tolerance_seconds)
    merged = nearest_merge(merged, l5, tolerance_seconds)
    
    before = len(merged)
    merged = merged.dropna(subset=["b2b_lat", "l5_lat"])
    print(f"  Matched {len(merged)}/{before} epochs across SPP/B2B/L5.")
    
    merged = merged.sort_values("timestamp_utc").reset_index(drop=True)

    # Pairwise deltas
    merged["d_spp_b2b_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.b2b_lat, r.b2b_lon), axis=1)
    merged["d_spp_l5_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.l5_lat, r.l5_lon), axis=1)
    merged["d_b2b_l5_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.b2b_lat, r.b2b_lon, r.l5_lat, r.l5_lon), axis=1)
    if all(c in merged.columns for c in ["spp_height", "b2b_height", "l5_height"]):
        merged["dv_spp_b2b_m"] = (merged["spp_height"] - merged["b2b_height"]).abs()
        merged["dv_spp_l5_m"] = (merged["spp_height"] - merged["l5_height"]).abs()
        merged["dv_b2b_l5_m"] = (merged["b2b_height"] - merged["l5_height"]).abs()

    # Dynamics from SPP consecutive epochs
    lat = merged["spp_lat"].to_numpy()
    lon = merged["spp_lon"].to_numpy()
    dt = merged["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:]
    dt[dt == 0] = np.nan

    dist = np.array([horizontal_distance_m(lat[i], lon[i], lat[i+1], lon[i+1]) for i in range(len(lat) - 1)])
    speed = np.insert(dist / dt, 0, np.nan)
    accel = np.insert(np.diff(speed) / dt, 0, np.nan)
    heading = np.insert(np.array([bearing_deg(lat[i], lon[i], lat[i+1], lon[i+1]) for i in range(len(lat) - 1)]), 0, np.nan)
    dh_wrapped = ((np.diff(heading) + 180) % 360) - 180
    heading_rate = np.insert(dh_wrapped / dt, 0, np.nan)

    merged["speed_mps"] = speed
    merged["acceleration_mps2"] = accel
    merged["heading_deg"] = heading
    merged["heading_rate_dps"] = heading_rate

    # Fill dynamic NaNs
    merged = merged.dropna(subset=["speed_mps", "acceleration_mps2", "heading_deg", "heading_rate_dps"]).reset_index(drop=True)

    # ECEF conversion & Stage 1 weight
    def ecef_cols(prefix):
        x, y, z = geodetic_to_ecef(merged[f"{prefix}_lat"].to_numpy(),
                                    merged[f"{prefix}_lon"].to_numpy(),
                                    merged[f"{prefix}_height"].to_numpy())
        return x, y, z

    spp_x, spp_y, spp_z = ecef_cols("spp")
    b2b_x, b2b_y, b2b_z = ecef_cols("b2b")
    l5_x, l5_y, l5_z = ecef_cols("l5")

    var_spp = np.full(len(merged), SPP_FIXED_STD_M ** 2)
    var_b2b, _ = epoch_variance(merged, "b2b", FALLBACK_STD_M["b2b"])
    var_l5, _ = epoch_variance(merged, "l5", FALLBACK_STD_M["l5"])

    w_sum = 1.0/var_spp + 1.0/var_b2b + 1.0/var_l5
    wx = (1.0/var_spp * spp_x + 1.0/var_b2b * b2b_x + 1.0/var_l5 * l5_x) / w_sum
    wy = (1.0/var_spp * spp_y + 1.0/var_b2b * b2b_y + 1.0/var_l5 * l5_y) / w_sum
    wz = (1.0/var_spp * spp_z + 1.0/var_b2b * b2b_z + 1.0/var_l5 * l5_z) / w_sum

    w_lat, w_lon, w_h = ecef_to_geodetic(wx, wy, wz)
    merged["weighted_lat"], merged["weighted_lon"], merged["weighted_height"] = w_lat, w_lon, w_h

    # Merge sat features
    sat["timestamp_utc"] = pd.to_datetime(sat["timestamp_utc"], utc=True)
    merged["timestamp_utc"] = pd.to_datetime(merged["timestamp_utc"], utc=True)
    merged = pd.merge_asof(
        merged.sort_values("timestamp_utc"),
        sat,
        on="timestamp_utc",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=1.0)
    )

    return merged


def train_and_predict(train_df, blind_df):
    """Trains final XGBoost models and corrects blind ENU coordinates."""
    # Safeguard: ensure all expected feature columns exist in blind_df
    for col in FEATURE_COLUMNS:
        if col not in blind_df.columns:
            blind_df[col] = np.nan

    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    X_blind = blind_df[FEATURE_COLUMNS].to_numpy()

    corrected_positions = {}
    
    # Train separate models for East, North, and Up residuals
    for target_col, key in [("target_east_m", "east"), ("target_north_m", "north"), ("target_up_m", "up")]:
        y_train = train_df[target_col].to_numpy()
        model = make_model()
        if HAVE_XGB:
            n = len(train_df)
            val_size = max(20, int(0.1 * n))
            model.fit(X_train[:-val_size], y_train[:-val_size],
                      eval_set=[(X_train[-val_size:], y_train[-val_size:])], verbose=False)
        else:
            model.fit(X_train, y_train)
            
        corrected_positions[key] = model.predict(X_blind)

    corr_lat, corr_lon, corr_height = local_enu_to_latlon(
        corrected_positions["east"], corrected_positions["north"], corrected_positions["up"],
        blind_df["weighted_lat"].to_numpy(), blind_df["weighted_lon"].to_numpy(),
        blind_df["weighted_height"].to_numpy()
    )
    
    blind_df["corrected_lat"] = corr_lat
    blind_df["corrected_lon"] = corr_lon
    blind_df["corrected_height"] = corr_height
    return blind_df


def clean_temp_parsed(folder_path):
    temp_dir = os.path.join(folder_path, "temp_parsed")
    if os.path.exists(temp_dir):
        for f in glob.glob(os.path.join(temp_dir, "*")):
            try: os.remove(f)
            except: pass
        try: os.rmdir(temp_dir)
        except: pass


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_new_drives.py <new_drive_folder_or_root>")
        sys.exit(1)
        
    target_path = sys.argv[1]
    
    # Find all training CSVs
    base_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    training_files = [
        os.path.join(base_dir, "Round1 1026-1035", "round1_fusion_dataset.csv"),
        os.path.join(base_dir, "Round1 1026-1035", "round1_baseline_error.csv"),
        os.path.join(base_dir, "Round2 1049-1057", "round2_fusion_dataset.csv"),
        os.path.join(base_dir, "Round2 1049-1057", "round2_baseline_error.csv"),
        os.path.join(base_dir, "Round3 1105-1111", "round3_fusion_dataset.csv"),
        os.path.join(base_dir, "Round3 1105-1111", "round3_baseline_error.csv"),
    ]
    
    print("Loading all labeled training rounds...")
    rounds = {}
    for i in range(0, 6, 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(training_files[i], training_files[i + 1])
    train_df = pd.concat(rounds.values(), ignore_index=True)
    print(f"Loaded {len(train_df)} training epochs.")

    # Search for directories containing SPP, B2B, and L5 files
    target_dirs = []
    if os.path.isdir(target_path):
        # Check if the directory itself is a drive folder
        spp, b2b, l5 = locate_drive_files(target_path)
        if spp and b2b and l5:
            target_dirs.append(target_path)
        else:
            # Walk subdirectories
            for root, dirs, files in os.walk(target_path):
                if "temp_parsed" in root:
                    continue
                spp, b2b, l5 = locate_drive_files(root)
                if spp and b2b and l5:
                    target_dirs.append(root)

    if not target_dirs:
        print("No folders with complete SPP, B2B, and L5 files found.")
        sys.exit(1)

    print(f"Found {len(target_dirs)} drive(s) to process:")
    for d in target_dirs:
        print(f"  - {d}")

    for drive_dir in target_dirs:
        print(f"\nProcessing drive: {drive_dir}")
        spp_file, b2b_file, l5_file = locate_drive_files(drive_dir)
        
        # 1. Parse and extract satellite features
        spp_csv, b2b_csv, l5_csv, sat_csv = parse_and_extract_features(drive_dir, spp_file, b2b_file, l5_file)
        
        # 2. Build aligned blind features
        print("  Aligning streams and building features...")
        blind_df = build_blind_features_with_sat(spp_csv, b2b_csv, l5_csv, sat_csv)
        
        # 3. Train final models and predict ENU corrections
        print("  Running inference and correcting positions...")
        pred_df = train_and_predict(train_df, blind_df)
        
        # 4. Save results
        out_csv = os.path.join(drive_dir, "final_corrected_trajectory.csv")
        out_cols = [
            "timestamp_utc", 
            "spp_lat", "spp_lon", "spp_height",
            "weighted_lat", "weighted_lon", "weighted_height",
            "corrected_lat", "corrected_lon", "corrected_height"
        ]
        pred_df[out_cols].to_csv(out_csv, index=False)
        print(f"  [SUCCESS] Wrote corrected trajectory -> {out_csv}")
        
        # 5. Clean up temp files
        clean_temp_parsed(drive_dir)


if __name__ == "__main__":
    main()
