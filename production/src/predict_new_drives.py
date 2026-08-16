"""
predict_new_drives.py

Automates parsing, satellite feature extraction, synchronization, and final
pipeline inference (Stage 1 Baseline + Stage 2 ML Hybrid Vertical + Stage 3 Kalman Filter)
on newly acquired GNSS testing drives (e.g. 10 KM / 20 KM rounds).

Key Architectural Rules:
  1. Zero Retraining: Loads pre-trained model (stage2_up.joblib) from models/production_v1/.
  2. Vertical-Only Correction: Preserves Stage 1 weighted_lat and weighted_lon (Physics Baseline),
     applying ML residual correction exclusively to weighted_height.
  3. Out-of-Distribution Check: Flags low_confidence epochs if features exceed calibration bounds,
     falling back to Stage 1 weighted_height.
  4. Stage 3 Kalman Filtering: Passes hybrid trajectory through a 6-state constant-velocity
     Kalman filter to produce continuous kalman_lat, kalman_lon, kalman_height positions.

Outputs a clean CSV trajectory:
  <drive_folder>/final_corrected_trajectory.csv
"""

import os
import sys
import glob
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

_CURR_DIR = str(Path(__file__).resolve().parent)
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
for p in [_CURR_DIR, _ROOT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from gnss_utils import horizontal_distance_m, bearing_deg

# Import pipeline dependencies
try:
    from parse_gnss_log import parse_file
    from extract_satellite_features import extract_satellite_features
    from train_fusion_model import FEATURE_COLUMNS
    from build_baseline_estimate import (
        load_full_source, nearest_merge, epoch_variance,
        geodetic_to_ecef, ecef_to_geodetic,
        FALLBACK_STD_M, SPP_FIXED_STD_M,
    )
    from kalman_refine import (
        kalman_filter_track, latlon_to_local_enu, local_enu_to_latlon,
    )
except ImportError:
    from production.src.parse_gnss_log import parse_file
    from production.src.extract_satellite_features import extract_satellite_features
    from production.src.train_fusion_model import FEATURE_COLUMNS
    from production.src.build_baseline_estimate import (
        load_full_source, nearest_merge, epoch_variance,
        geodetic_to_ecef, ecef_to_geodetic,
        FALLBACK_STD_M, SPP_FIXED_STD_M,
    )
    from production.src.kalman_refine import (
        kalman_filter_track, latlon_to_local_enu, local_enu_to_latlon,
    )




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
    
    for in_file, out_csv, name in [(spp_file, spp_csv, "SPP"), (b2b_file, b2b_csv, "B2B"), (l5_file, l5_csv, "L5")]:
        print(f"  Parsing {name} ({os.path.basename(in_file)}) -> {out_csv}...")
        if in_file.lower().endswith(".csv"):
            df = pd.read_csv(in_file)
            df.to_csv(out_csv, index=False)
        else:
            parsed_df, fmt = parse_file(in_file)
            if isinstance(parsed_df, pd.DataFrame):
                parsed_df.to_csv(out_csv, index=False)
            else:
                print(f"  [WARN] Could not parse raw log: {in_file}")
    
    print(f"  Extracting satellite features -> {sat_csv}...")
    try:
        if not spp_file.lower().endswith(".csv"):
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
    rename_map = {str(c): f"{prefix}_{c}" for c in keep if c != "timestamp_utc"}
    df.columns = [rename_map.get(str(c), str(c)) for c in df.columns]
    return df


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
            "sat_count": spp["spp_num_sats"] if "spp_num_sats" in spp.columns else 12,
            "mean_elevation": 45.0,
            "low_elev_count": 0,
            "geom_variance": 0.05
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

    from typing import cast
    # Merge sat features
    sat["timestamp_utc"] = pd.to_datetime(sat["timestamp_utc"], utc=True)
    merged["timestamp_utc"] = pd.to_datetime(merged["timestamp_utc"], utc=True)
    merged = pd.merge_asof(
        merged.sort_values("timestamp_utc"),
        sat,
        on="timestamp_utc",
        direction="nearest",
        tolerance=cast(pd.Timedelta, pd.Timedelta(seconds=1.0))
    )

    return merged


def load_production_model():
    """Loads pre-trained Stage 2 model and metadata. Hard-errors if missing."""
    curr_dir = Path(__file__).resolve().parent
    candidate_dirs = [
        curr_dir.parent / "models" / "production_v1",
        curr_dir / "models" / "production_v1",
        curr_dir.parent.parent / "models" / "production_v1"
    ]
    
    model_path, info_path = None, None
    for m_dir in candidate_dirs:
        m_file = m_dir / "stage2_up.joblib"
        i_file = m_dir / "model_info.json"
        if m_file.exists() and i_file.exists():
            model_path, info_path = m_file, i_file
            break

    if model_path is None or info_path is None:
        raise FileNotFoundError(
            f"ERROR: Pre-trained production model missing in candidate locations:\n"
            f"  {candidate_dirs}\n"
            f"Inference script does NOT train models automatically.\n"
            f"Please run 'python src/export_production_model.py' to generate model binaries first."
        )
        
    model = joblib.load(model_path)
    with open(info_path, "r") as f:
        metadata = json.load(f)
        
    print(f"  [MODEL] Loaded pre-trained vertical model: {model_path}")
    return model, metadata


def check_feature_confidence(df, metadata):
    """Sanity check: flags low_confidence=True if features exceed training bounds."""
    bounds = metadata.get("feature_calibration_bounds", {})
    low_confidence = np.zeros(len(df), dtype=bool)
    
    for col, stats in bounds.items():
        if col in df.columns:
            p99 = stats.get("p99", stats.get("max", np.inf))
            max_val = stats.get("max", np.inf)
            p01 = stats.get("p01", stats.get("min", -np.inf))
            min_val = stats.get("min", -np.inf)
            
            # Upper limit threshold (1.5x p99 or 1.25x max): Allows 20-50% statistical headroom
            # above observed training extremes before flagging anomalous noise/spikes.
            upper_limit = max(p99 * 1.5, max_val * 1.25)
            
            # Lower limit threshold for position/height features: Allows up to 20-25% lower physical
            # elevation variance (min * 0.8 / p01 * 0.75) while flagging severe domain shifts
            # (e.g. low-elevation 1.7-4.9m drives vs 6.1-13.1m training altitude range).
            if "height" in col or "lat" in col or "lon" in col:
                lower_limit = min(p01 * 0.75, min_val * 0.8)
            else:
                lower_limit = -np.inf
            
            vals = df[col].to_numpy()
            oof_mask = (vals > upper_limit) | (vals < lower_limit)
            low_confidence = low_confidence | oof_mask
            
    return low_confidence


def run_pipeline_inference(blind_df, model=None, metadata=None, enable_experimental_ml=False):
    """Runs Stage 2 ML Vertical prediction (if enabled) and Stage 3 Kalman Filtering."""
    if enable_experimental_ml and model is not None and metadata is not None:
        print("  [WARNING] Enabling Stage 2 ML Residual Correction (Experimental Research Module).")
        print("  Audited out-of-fold performance shows potential vertical degradation on unseen environments.")
        # Ensure all feature columns exist
        for col in FEATURE_COLUMNS:
            if col not in blind_df.columns:
                blind_df[col] = np.nan

        X_blind = blind_df[FEATURE_COLUMNS].to_numpy()
        pred_up = model.predict(X_blind)
        
        # Out-of-Distribution sanity check
        low_conf = check_feature_confidence(blind_df, metadata)
        num_low = np.sum(low_conf)
        if num_low > 0:
            print(f"  [OOD GATE] Flagged {num_low}/{len(blind_df)} epochs as low confidence. Falling back to Stage 1 height.")
            pred_up = np.where(low_conf, 0.0, pred_up)
            
        blind_df["corrected_lat"] = blind_df["weighted_lat"]
        blind_df["corrected_lon"] = blind_df["weighted_lon"]
        blind_df["corrected_height"] = blind_df["weighted_height"] + pred_up
        blind_df["low_confidence"] = low_conf
    else:
        print("  • Stage 2 ML bypassed by default (Production Standard: Stage 1 Physics Baseline Height).")
        blind_df["corrected_lat"] = blind_df["weighted_lat"]
        blind_df["corrected_lon"] = blind_df["weighted_lon"]
        blind_df["corrected_height"] = blind_df["weighted_height"]
        blind_df["low_confidence"] = np.zeros(len(blind_df), dtype=bool)

    # 3. Stage 3 Constant-Velocity Kalman Filter
    ref_lat = blind_df["weighted_lat"].iloc[0]
    ref_lon = blind_df["weighted_lon"].iloc[0]
    ref_h = blind_df["weighted_height"].iloc[0]
    
    east, north, up = latlon_to_local_enu(
        blind_df["corrected_lat"].to_numpy(),
        blind_df["corrected_lon"].to_numpy(),
        blind_df["corrected_height"].to_numpy(),
        ref_lat, ref_lon, ref_h
    )
    
    dt_arr = np.insert(blind_df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)
    
    # Per-epoch measurement variance
    if all(c in blind_df.columns for c in ["b2b_std_x", "b2b_std_y", "b2b_std_z", "l5_std_x", "l5_std_y", "l5_std_z"]):
        var_b2b = (blind_df["b2b_std_x"]**2 + blind_df["b2b_std_y"]**2 + blind_df["b2b_std_z"]**2) / 3.0
        var_l5 = (blind_df["l5_std_x"]**2 + blind_df["l5_std_y"]**2 + blind_df["l5_std_z"]**2) / 3.0
        var_combined = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6))
        r_var = var_combined.to_numpy()
    else:
        r_var = np.full(len(blind_df), 0.25)
        
    f_east, f_north, f_up = kalman_filter_track(east, north, up, r_var, dt_arr)
    
    f_lat, f_lon, f_h = local_enu_to_latlon(f_east, f_north, f_up, ref_lat, ref_lon, ref_h)
    blind_df["kalman_lat"] = f_lat
    blind_df["kalman_lon"] = f_lon
    blind_df["kalman_height"] = f_h
    
    return blind_df


def clean_temp_parsed(folder_path):
    temp_dir = os.path.join(folder_path, "temp_parsed")
    if os.path.exists(temp_dir):
        for f in glob.glob(os.path.join(temp_dir, "*")):
            try: os.remove(f)
            except OSError: pass
        try: os.rmdir(temp_dir)
        except OSError: pass


def process_drive_folder(target_path, enable_experimental_ml=False):
    model, metadata = None, None
    if enable_experimental_ml:
        model, metadata = load_production_model()

    # Search for directories containing SPP, B2B, and L5 files
    target_dirs = []
    if os.path.isdir(target_path):
        spp, b2b, l5 = locate_drive_files(target_path)
        if spp and b2b and l5:
            target_dirs.append(target_path)
        else:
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
        print("  Aligning streams and building Stage 1 baseline...")
        blind_df = build_blind_features_with_sat(spp_csv, b2b_csv, l5_csv, sat_csv)
        
        # 3. Pre-trained ML inference & Stage 3 Kalman filtering
        print("  Applying Stage 3 Kalman filter (Stage 1 Physics Baseline Height)..." if not enable_experimental_ml else "  Applying Stage 2 ML height model & Stage 3 Kalman filter...")
        pred_df = run_pipeline_inference(blind_df, model, metadata, enable_experimental_ml=enable_experimental_ml)
        
        # 4. Save results
        out_csv = os.path.join(drive_dir, "final_corrected_trajectory.csv")
        out_cols = [
            "timestamp_utc", 
            "spp_lat", "spp_lon", "spp_height",
            "weighted_lat", "weighted_lon", "weighted_height",
            "corrected_lat", "corrected_lon", "corrected_height",
            "kalman_lat", "kalman_lon", "kalman_height",
            "low_confidence"
        ]
        pred_df[out_cols].to_csv(out_csv, index=False)
        print(f"  [SUCCESS] Wrote trajectory -> {out_csv}")
        
        # 5. Clean up temp files
        clean_temp_parsed(drive_dir)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Automated GNSS Drive Pipeline Inference")
    parser.add_argument("target_path", nargs="?", default="10 KM/Round 1", help="Path to drive folder")
    parser.add_argument("--enable-experimental-ml", action="store_true", default=False,
                        help="Enable experimental Stage 2 ML vertical residual model (Research/Evaluation only)")
    args = parser.parse_args()

    process_drive_folder(args.target_path, enable_experimental_ml=args.enable_experimental_ml)


if __name__ == "__main__":
    main()
