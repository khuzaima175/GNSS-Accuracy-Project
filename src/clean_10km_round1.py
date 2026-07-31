"""
clean_10km_round1.py

Parses, cleans, aligns, and extracts features for 10 KM Round 1 GNSS data.
Outputs clean CSV files into '10 KM/Round 1/' and 'data/processed/10KM_Round1/'.

Generated CSV Files:
  1. 10km_spp_parsed.csv               - Parsed NMEA SPP log (GGA sentence positions + geoid fix)
  2. 10km_l5_parsed.csv                - Parsed NovAtel L5 solution log (#BESTXYZA position + stds)
  3. 10km_b2b_parsed.csv               - Parsed NovAtel B2b solution log (#BESTXYZA position + stds)
  4. 10km_sat_features.csv             - Epoch-level satellite signal/constellation quality features
  5. 10km_aligned_fusion_dataset.csv   - Time-synchronized feature matrix across SPP/B2B/L5
  6. final_corrected_trajectory.csv    - Final Stage 1 Baseline + Stage 2 ML Corrected trajectory
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Geod

# Ensure src directory is in path
SRC_DIR = Path(__file__).parent.resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from parse_gnss_log import parse_file
from extract_satellite_features import extract_satellite_features, extract_bestxyza_features
from train_fusion_model import (
    load_round, make_model, FEATURE_COLUMNS, HAVE_XGB,
    local_enu_to_latlon,
)
from build_baseline_estimate import (
    nearest_merge, epoch_variance, geodetic_to_ecef, ecef_to_geodetic,
    FALLBACK_STD_M, SPP_FIXED_STD_M,
)

GEOD = Geod(ellps="WGS84")


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def bearing_deg(lat1, lon1, lat2, lon2):
    fwd_az, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    return (fwd_az + 360) % 360


def load_full_source_for_prediction(df, prefix):
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    keep = ["timestamp_utc", "lat", "lon"]
    for col in ["height", "fix_quality", "std_x", "std_y", "std_z",
                "ecef_x", "ecef_y", "ecef_z", "num_sats", "hdop"]:
        if col in df.columns:
            keep.append(col)
    df = df[keep].copy()
    rename_map = {c: f"{prefix}_{c}" for c in keep if c != "timestamp_utc"}
    return df.rename(columns=rename_map)


def clean_and_process_10km_round1(round1_dir, out_processed_dir):
    round1_dir = Path(round1_dir)
    out_processed_dir = Path(out_processed_dir)
    out_processed_dir.mkdir(parents=True, exist_ok=True)

    spp_raw = round1_dir / "10km_SPP"
    l5_raw = round1_dir / "20240822070459_L5.sol"
    b2b_raw = round1_dir / "20240822070813_B2b.sol"

    print("==================================================")
    print(" 1. PARSING RAW LOG FILES FOR 10 KM ROUND 1")
    print("==================================================")

    print(f"Parsing SPP log: {spp_raw}...")
    df_spp, fmt_spp = parse_file(str(spp_raw))
    print(f"  -> SPP format: {fmt_spp}, records: {len(df_spp)}")

    print(f"Parsing L5 log: {l5_raw}...")
    df_l5, fmt_l5 = parse_file(str(l5_raw))
    print(f"  -> L5 format: {fmt_l5}, records: {len(df_l5)}")

    print(f"Parsing B2b log: {b2b_raw}...")
    df_b2b, fmt_b2b = parse_file(str(b2b_raw))
    print(f"  -> B2b format: {fmt_b2b}, records: {len(df_b2b)}")

    # Extract satellite features — prefer BESTXYZA .sol (L5 then B2b), fallback to NMEA GSV/GSA
    sat_csv_temp = round1_dir / "10km_sat_features.csv"
    print("\nExtracting Satellite Signal & Constellation Features...")
    df_sat = pd.DataFrame()

    # Priority 1: BESTXYZA records in L5 .sol (contain real sat counts + position sigmas)
    for sol_path, label in [(l5_raw, 'L5'), (b2b_raw, 'B2b')]:
        if sol_path.exists():
            print(f"  Trying BESTXYZA extraction from {label} .sol file...")
            df_sat = extract_bestxyza_features(str(sol_path))
            if not df_sat.empty:
                print(f"  [OK] Extracted {len(df_sat)} epochs of BESTXYZA satellite features from {label}")
                sat_csv_temp.parent.mkdir(parents=True, exist_ok=True)
                df_sat.to_csv(sat_csv_temp, index=False)
                df_sat = pd.read_csv(sat_csv_temp, parse_dates=["timestamp_utc"])
                break

    # Priority 2: NMEA GSV/GSA in the SPP log (only if present)
    if df_sat.empty:
        try:
            extract_satellite_features(str(spp_raw), str(sat_csv_temp))
            df_sat = pd.read_csv(sat_csv_temp, parse_dates=["timestamp_utc"])
            if df_sat.empty:
                raise ValueError("Empty feature set from NMEA extraction")
            print(f"  [OK] Extracted {len(df_sat)} epochs of NMEA satellite features")
        except Exception as e:
            print(f"  [WARN] NMEA satellite feature extraction failed: {e}")

    # Priority 3: Last-resort hardcoded fallback (model output should NOT be trusted)
    if df_sat.empty:
        print("  [WARN] No real satellite features available — using hardcoded fallback defaults.")
        print("  [WARN] Stage 2 ML output for this drive is NOT reliable without real SNR/PDOP.")
        df_sat = pd.DataFrame({
            "timestamp_utc": df_spp["timestamp_utc"],
            "snr_mean": 38.0, "snr_std": 4.0, "snr_max": 45.0,
            "num_low_elev_sats": 0, "num_high_snr_sats": 8,
            "pdop": 1.2, "vdop": 0.8
        })

    print("\n==================================================")
    print(" 2. SAVING CLEAN INDIVIDUAL PARSED CSVs")
    print("==================================================")

    # Save individual parsed CSVs into both directories
    for target_folder in [round1_dir, out_processed_dir]:
        df_spp.to_csv(target_folder / "10km_spp_parsed.csv", index=False)
        df_l5.to_csv(target_folder / "10km_l5_parsed.csv", index=False)
        df_b2b.to_csv(target_folder / "10km_b2b_parsed.csv", index=False)
        df_sat.to_csv(target_folder / "10km_sat_features.csv", index=False)
        print(f"  Saved clean CSVs -> {target_folder}")

    print("\n==================================================")
    print(" 3. ALIGNING STREAMS & BUILDING FUSION FEATURE MATRIX")
    print("==================================================")

    spp_full = load_full_source_for_prediction(df_spp, "spp")
    b2b_full = load_full_source_for_prediction(df_b2b, "b2b")
    l5_full = load_full_source_for_prediction(df_l5, "l5")

    merged = nearest_merge(spp_full, b2b_full, tolerance_seconds=1.0)
    merged = nearest_merge(merged, l5_full, tolerance_seconds=1.0)
    before_drop = len(merged)
    merged = merged.dropna(subset=["b2b_lat", "l5_lat"]).sort_values("timestamp_utc").reset_index(drop=True)
    print(f"  Matched {len(merged)} / {before_drop} epochs across SPP/B2B/L5 within 1.0s window.")
    print(f"  Timestamp range: {merged['timestamp_utc'].min()} to {merged['timestamp_utc'].max()}")

    # Compute pairwise horizontal and vertical deltas
    merged["d_spp_b2b_m"] = merged.apply(lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.b2b_lat, r.b2b_lon), axis=1)
    merged["d_spp_l5_m"] = merged.apply(lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.l5_lat, r.l5_lon), axis=1)
    merged["d_b2b_l5_m"] = merged.apply(lambda r: horizontal_distance_m(r.b2b_lat, r.b2b_lon, r.l5_lat, r.l5_lon), axis=1)

    if all(c in merged.columns for c in ["spp_height", "b2b_height", "l5_height"]):
        merged["dv_spp_b2b_m"] = (merged["spp_height"] - merged["b2b_height"]).abs()
        merged["dv_spp_l5_m"] = (merged["spp_height"] - merged["l5_height"]).abs()
        merged["dv_b2b_l5_m"] = (merged["b2b_height"] - merged["l5_height"]).abs()

    # Kinematics from consecutive SPP fixes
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

    # Drop dynamic NaN boundary rows (first 2 rows)
    merged = merged.dropna(subset=["speed_mps", "acceleration_mps2", "heading_deg", "heading_rate_dps"]).reset_index(drop=True)
    print(f"  Valid kinematic features after boundary handling: {len(merged)} epochs")

    # Stage 1 Physics-Weighted Estimate in ECEF
    def get_ecef(prefix):
        return geodetic_to_ecef(merged[f"{prefix}_lat"].to_numpy(),
                                merged[f"{prefix}_lon"].to_numpy(),
                                merged[f"{prefix}_height"].to_numpy())

    spp_x, spp_y, spp_z = get_ecef("spp")
    b2b_x, b2b_y, b2b_z = get_ecef("b2b")
    l5_x, l5_y, l5_z = get_ecef("l5")

    var_spp = np.full(len(merged), SPP_FIXED_STD_M ** 2)
    var_b2b, _ = epoch_variance(merged, "b2b", FALLBACK_STD_M["b2b"])
    var_l5, _ = epoch_variance(merged, "l5", FALLBACK_STD_M["l5"])

    w_sum = 1.0 / var_spp + 1.0 / var_b2b + 1.0 / var_l5
    wx = (spp_x / var_spp + b2b_x / var_b2b + l5_x / var_l5) / w_sum
    wy = (spp_y / var_spp + b2b_y / var_b2b + l5_y / var_l5) / w_sum
    wz = (spp_z / var_spp + b2b_z / var_b2b + l5_z / var_l5) / w_sum

    w_lat, w_lon, w_h = ecef_to_geodetic(wx, wy, wz)
    merged["weighted_lat"], merged["weighted_lon"], merged["weighted_height"] = w_lat, w_lon, w_h

    # Merge satellite features
    df_sat["timestamp_utc"] = pd.to_datetime(df_sat["timestamp_utc"], utc=True)
    merged["timestamp_utc"] = pd.to_datetime(merged["timestamp_utc"], utc=True)
    merged = pd.merge_asof(
        merged.sort_values("timestamp_utc"),
        df_sat,
        on="timestamp_utc",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=1.0)
    )

    # Save aligned dataset
    for target_folder in [round1_dir, out_processed_dir]:
        merged.to_csv(target_folder / "10km_aligned_fusion_dataset.csv", index=False)

    print("\n==================================================")
    print(" 4. STAGE 2 ML INFERENCE (TRAINED MODEL)")
    print("==================================================")

    # Load trained models from Rounds 1-3
    base_dir = SRC_DIR.parent / "data" / "processed"
    training_files = [
        base_dir / "Round1 1026-1035" / "round1_fusion_dataset.csv",
        base_dir / "Round1 1026-1035" / "round1_baseline_error.csv",
        base_dir / "Round2 1049-1057" / "round2_fusion_dataset.csv",
        base_dir / "Round2 1049-1057" / "round2_baseline_error.csv",
        base_dir / "Round3 1105-1111" / "round3_fusion_dataset.csv",
        base_dir / "Round3 1105-1111" / "round3_baseline_error.csv",
    ]

    rounds = {}
    for i in range(0, 6, 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(str(training_files[i]), str(training_files[i + 1]))
    train_df = pd.concat(rounds.values(), ignore_index=True)
    print(f"Loaded {len(train_df)} training epochs across Rounds 1-3.")

    for col in FEATURE_COLUMNS:
        if col not in merged.columns:
            merged[col] = np.nan

    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    X_blind = merged[FEATURE_COLUMNS].to_numpy()

    corr_enu = {}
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
        corr_enu[key] = model.predict(X_blind)

    corr_lat, corr_lon, corr_height = local_enu_to_latlon(
        corr_enu["east"], corr_enu["north"], corr_enu["up"],
        merged["weighted_lat"].to_numpy(), merged["weighted_lon"].to_numpy(), merged["weighted_height"].to_numpy()
    )

    merged["corrected_lat"] = corr_lat
    merged["corrected_lon"] = corr_lon
    merged["corrected_height"] = corr_height

    output_cols = [
        "timestamp_utc",
        "spp_lat", "spp_lon", "spp_height",
        "b2b_lat", "b2b_lon", "b2b_height",
        "l5_lat", "l5_lon", "l5_height",
        "weighted_lat", "weighted_lon", "weighted_height",
        "corrected_lat", "corrected_lon", "corrected_height"
    ]
    trajectory_df = merged[output_cols].copy()

    for target_folder in [round1_dir, out_processed_dir]:
        trajectory_df.to_csv(target_folder / "final_corrected_trajectory.csv", index=False)

    print("\n==================================================")
    print(" 5. COMPUTING COMPARATIVE DISPLACEMENT METRICS")
    print("==================================================")

    # Compute horizontal distance from SPP reference
    d_spp_w = [horizontal_distance_m(r.spp_lat, r.spp_lon, r.weighted_lat, r.weighted_lon) for _, r in trajectory_df.iterrows()]
    d_spp_c = [horizontal_distance_m(r.spp_lat, r.spp_lon, r.corrected_lat, r.corrected_lon) for _, r in trajectory_df.iterrows()]
    d_w_c = [horizontal_distance_m(r.weighted_lat, r.weighted_lon, r.corrected_lat, r.corrected_lon) for _, r in trajectory_df.iterrows()]
    d_spp_b2b = [horizontal_distance_m(r.spp_lat, r.spp_lon, r.b2b_lat, r.b2b_lon) for _, r in trajectory_df.iterrows()]
    d_spp_l5 = [horizontal_distance_m(r.spp_lat, r.spp_lon, r.l5_lat, r.l5_lon) for _, r in trajectory_df.iterrows()]
    d_b2b_l5 = [horizontal_distance_m(r.b2b_lat, r.b2b_lon, r.l5_lat, r.l5_lon) for _, r in trajectory_df.iterrows()]

    print(f"Total Aligned Epochs: {len(trajectory_df)}")
    print(f"Time Range: {trajectory_df['timestamp_utc'].min()} -> {trajectory_df['timestamp_utc'].max()}")
    print("\nHorizontal Distances (Meters):")
    print(f"  SPP vs B2B             : Mean = {np.mean(d_spp_b2b):.3f} m,  RMS = {np.sqrt(np.mean(np.array(d_spp_b2b)**2)):.3f} m")
    print(f"  SPP vs L5              : Mean = {np.mean(d_spp_l5):.3f} m,  RMS = {np.sqrt(np.mean(np.array(d_spp_l5)**2)):.3f} m")
    print(f"  B2B vs L5              : Mean = {np.mean(d_b2b_l5):.3f} m,  RMS = {np.sqrt(np.mean(np.array(d_b2b_l5)**2)):.3f} m")
    print(f"  SPP vs Stage 1 Baseline: Mean = {np.mean(d_spp_w):.3f} m,  RMS = {np.sqrt(np.mean(np.array(d_spp_w)**2)):.3f} m")
    print(f"  SPP vs Stage 2 ML      : Mean = {np.mean(d_spp_c):.3f} m,  RMS = {np.sqrt(np.mean(np.array(d_spp_c)**2)):.3f} m")
    print(f"  Stage 1 vs Stage 2 ML  : Mean = {np.mean(d_w_c):.3f} m,  RMS = {np.sqrt(np.mean(np.array(d_w_c)**2)):.3f} m")

    return df_spp, df_l5, df_b2b, trajectory_df


if __name__ == "__main__":
    r1_dir = "10 KM/Round 1"
    out_dir = "data/processed/10KM_Round1"
    clean_and_process_10km_round1(r1_dir, out_dir)
