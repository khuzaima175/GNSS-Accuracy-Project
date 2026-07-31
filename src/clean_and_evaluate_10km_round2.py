"""
clean_and_evaluate_10km_round2.py

Automates complete parsing, cleaning, feature extraction, 3-stream alignment, ML inference,
metric evaluation (Horizontal, Vertical, 3D RMS), and publication-quality plotting
for 10 KM Round 2 GNSS data.

Outputs:
  - 10 KM/Round 2/ & data/processed/10KM_Round2/:
      1. 10km_spp_parsed.csv
      2. 10km_l5_parsed.csv
      3. 10km_b2b_parsed.csv
      4. 10km_sat_features.csv
      5. 10km_aligned_fusion_dataset.csv
      6. final_corrected_trajectory.csv
      7. 10km_round2_epoch_full_log.csv
      8. 10km_round2_evaluation_summary.csv
      9. 10km_round2_rms_bar_chart.png
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Geod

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


def h_dist(lat1, lon1, lat2, lon2):
    _, _, d = GEOD.inv(lon1, lat1, lon2, lat2)
    return d


def h_dist_vec(lats1, lons1, lats2, lons2):
    return np.array([
        h_dist(a, b, c, d)
        for a, b, c, d in zip(lats1, lons1, lats2, lons2)
    ])


def bearing_deg(lat1, lon1, lat2, lon2):
    fwd_az, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    return (fwd_az + 360) % 360


def calc_stats(series):
    s = series.dropna().to_numpy()
    if len(s) == 0:
        return {k: np.nan for k in ["mean", "median", "rms", "std", "min", "max", "p95"]}
    return {
        "mean": float(np.mean(s)),
        "median": float(np.median(s)),
        "rms": float(np.sqrt(np.mean(s ** 2))),
        "std": float(np.std(s)),
        "min": float(np.min(s)),
        "max": float(np.max(s)),
        "p95": float(np.percentile(s, 95))
    }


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


def run_pipeline_round2():
    r2_dir = Path("10 KM/Round 2")
    out_proc_dir = Path("data/processed/10KM_Round2")
    results_dir = Path("results")

    out_proc_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    spp_raw = r2_dir / "10km_SPP"
    l5_raw = r2_dir / "20240822072237_L5.sol"
    b2b_raw = r2_dir / "20240822072409_b2b.sol"

    print("==================================================")
    print(" 1. PARSING RAW LOG FILES FOR 10 KM ROUND 2")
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

    # Satellite features — prefer BESTXYZA .sol (L5 then B2b), fallback to NMEA GSV/GSA
    sat_csv_temp = r2_dir / "10km_sat_features.csv"
    print("\nExtracting Satellite Signal & Constellation Features...")
    df_sat = pd.DataFrame()

    # Priority 1: BESTXYZA records in L5 .sol (real sat counts + position sigmas)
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

    # Priority 2: NMEA GSV/GSA in the SPP log
    if df_sat.empty:
        try:
            extract_satellite_features(str(spp_raw), str(sat_csv_temp))
            df_sat = pd.read_csv(sat_csv_temp, parse_dates=["timestamp_utc"])
            if df_sat.empty:
                raise ValueError("Empty feature set from NMEA extraction")
            print(f"  [OK] Extracted {len(df_sat)} epochs of NMEA satellite features")
        except Exception as e:
            print(f"  [WARN] NMEA satellite feature extraction failed: {e}")

    # Priority 3: Last-resort hardcoded fallback (Stage 2 output NOT reliable)
    if df_sat.empty:
        print("  [WARN] No real satellite features — using hardcoded fallback defaults.")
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

    for target_folder in [r2_dir, out_proc_dir]:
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
    merged["d_spp_b2b_m"] = merged.apply(lambda r: h_dist(r.spp_lat, r.spp_lon, r.b2b_lat, r.b2b_lon), axis=1)
    merged["d_spp_l5_m"] = merged.apply(lambda r: h_dist(r.spp_lat, r.spp_lon, r.l5_lat, r.l5_lon), axis=1)
    merged["d_b2b_l5_m"] = merged.apply(lambda r: h_dist(r.b2b_lat, r.b2b_lon, r.l5_lat, r.l5_lon), axis=1)

    if all(c in merged.columns for c in ["spp_height", "b2b_height", "l5_height"]):
        merged["dv_spp_b2b_m"] = (merged["spp_height"] - merged["b2b_height"]).abs()
        merged["dv_spp_l5_m"] = (merged["spp_height"] - merged["l5_height"]).abs()
        merged["dv_b2b_l5_m"] = (merged["b2b_height"] - merged["l5_height"]).abs()

    # Kinematics from consecutive SPP fixes
    lat = merged["spp_lat"].to_numpy()
    lon = merged["spp_lon"].to_numpy()
    dt = merged["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:]
    dt[dt == 0] = np.nan

    dist = np.array([h_dist(lat[i], lon[i], lat[i+1], lon[i+1]) for i in range(len(lat) - 1)])
    speed = np.insert(dist / dt, 0, np.nan)
    accel = np.insert(np.diff(speed) / dt, 0, np.nan)
    heading = np.insert(np.array([bearing_deg(lat[i], lon[i], lat[i+1], lon[i+1]) for i in range(len(lat) - 1)]), 0, np.nan)
    dh_wrapped = ((np.diff(heading) + 180) % 360) - 180
    heading_rate = np.insert(dh_wrapped / dt, 0, np.nan)

    merged["speed_mps"] = speed
    merged["acceleration_mps2"] = accel
    merged["heading_deg"] = heading
    merged["heading_rate_dps"] = heading_rate

    # Drop dynamic boundary NaNs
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

    for target_folder in [r2_dir, out_proc_dir]:
        merged.to_csv(target_folder / "10km_aligned_fusion_dataset.csv", index=False)

    print("\n==================================================")
    print(" 4. STAGE 2 ML INFERENCE (TRAINED MODEL)")
    print("==================================================")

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

    for target_folder in [r2_dir, out_proc_dir]:
        trajectory_df.to_csv(target_folder / "final_corrected_trajectory.csv", index=False)

    print("\n==================================================")
    print(" 5. COMPUTING HORIZONTAL, VERTICAL & 3D METRICS")
    print("==================================================")

    df_eval = pd.read_csv(r2_dir / "final_corrected_trajectory.csv", parse_dates=["timestamp_utc"])
    df_eval = df_eval.sort_values("timestamp_utc").reset_index(drop=True)

    epoch_log = pd.DataFrame()
    epoch_log["timestamp_utc"] = df_eval["timestamp_utc"]
    epoch_log["epoch_index"] = df_eval.index + 1

    pairs = [
        ("spp", "b2b", "SPP vs PPP-B2b"),
        ("spp", "l5", "SPP vs L5"),
        ("b2b", "l5", "PPP-B2b vs L5"),
        ("spp", "weighted", "SPP vs Stage 1 Baseline"),
        ("spp", "corrected", "SPP vs Stage 2 ML Corrected"),
        ("weighted", "corrected", "Stage 1 Baseline vs Stage 2 ML"),
        ("b2b", "corrected", "PPP-B2b vs Stage 2 ML"),
        ("l5", "corrected", "L5 vs Stage 2 ML"),
    ]

    summary_rows = []

    for ref_prefix, tgt_prefix, label in pairs:
        ref_lat = df_eval[f"{ref_prefix}_lat"].to_numpy()
        ref_lon = df_eval[f"{ref_prefix}_lon"].to_numpy()
        ref_h = df_eval[f"{ref_prefix}_height"].to_numpy()

        tgt_lat = df_eval[f"{tgt_prefix}_lat"].to_numpy()
        tgt_lon = df_eval[f"{tgt_prefix}_lon"].to_numpy()
        tgt_h = df_eval[f"{tgt_prefix}_height"].to_numpy()

        h_err = h_dist_vec(ref_lat, ref_lon, tgt_lat, tgt_lon)
        v_err = np.abs(tgt_h - ref_h)
        d3_err = np.sqrt(h_err ** 2 + v_err ** 2)

        pair_key = f"{ref_prefix}_vs_{tgt_prefix}"
        epoch_log[f"{pair_key}_h_m"] = h_err
        epoch_log[f"{pair_key}_v_m"] = v_err
        epoch_log[f"{pair_key}_3d_m"] = d3_err

        st_h = calc_stats(pd.Series(h_err))
        st_v = calc_stats(pd.Series(v_err))
        st_3d = calc_stats(pd.Series(d3_err))

        summary_rows.append({
            "Comparison": label,
            "H_Mean_m": round(st_h["mean"], 3),
            "H_Median_m": round(st_h["median"], 3),
            "H_RMS_m": round(st_h["rms"], 3),
            "H_Std_m": round(st_h["std"], 3),
            "H_Max_m": round(st_h["max"], 3),
            "H_P95_m": round(st_h["p95"], 3),
            "V_Mean_m": round(st_v["mean"], 3),
            "V_Median_m": round(st_v["median"], 3),
            "V_RMS_m": round(st_v["rms"], 3),
            "V_Std_m": round(st_v["std"], 3),
            "V_Max_m": round(st_v["max"], 3),
            "V_P95_m": round(st_v["p95"], 3),
            "3D_Mean_m": round(st_3d["mean"], 3),
            "3D_Median_m": round(st_3d["median"], 3),
            "3D_RMS_m": round(st_3d["rms"], 3),
            "3D_Std_m": round(st_3d["std"], 3),
            "3D_Max_m": round(st_3d["max"], 3),
            "3D_P95_m": round(st_3d["p95"], 3),
        })

    summary_df = pd.DataFrame(summary_rows)

    for target_folder in [r2_dir, out_proc_dir]:
        epoch_log.to_csv(target_folder / "10km_round2_epoch_full_log.csv", index=False)
        summary_df.to_csv(target_folder / "10km_round2_evaluation_summary.csv", index=False)
        print(f"  Saved epoch log & evaluation summary -> {target_folder}")

    print("\n==========================================================================================")
    print(" 10 KM ROUND 2 — HORIZONTAL, VERTICAL & 3D METRICS (METERS)")
    print("==========================================================================================")
    print(summary_df.to_string(index=False))
    print("==========================================================================================\n")

    print("\n==================================================")
    print(" 6. GENERATING PUBLICATION-QUALITY BAR CHARTS")
    print("==================================================")

    summary_map = summary_df.set_index("Comparison").to_dict(orient="index")

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 1.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)

    colors = {
        "Horizontal": "#1f77b4",
        "Vertical": "#2ca02c",
        "3D": "#d62728"
    }

    panel1_keys = [
        ("SPP vs PPP-B2b", "PPP-B2b"),
        ("SPP vs L5", "L5"),
        ("SPP vs Stage 1 Baseline", "Stage 1 Baseline"),
        ("SPP vs Stage 2 ML Corrected", "Stage 2 ML Model"),
    ]

    labels1 = [item[1] for item in panel1_keys]
    h_rms1 = [summary_map[item[0]]["H_RMS_m"] for item in panel1_keys]
    v_rms1 = [summary_map[item[0]]["V_RMS_m"] for item in panel1_keys]
    d3_rms1 = [summary_map[item[0]]["3D_RMS_m"] for item in panel1_keys]

    x1 = np.arange(len(labels1))
    width = 0.25

    rects1 = ax1.bar(x1 - width, h_rms1, width, label="Horizontal RMS", color=colors["Horizontal"], edgecolor="black", linewidth=0.6)
    rects2 = ax1.bar(x1, v_rms1, width, label="Vertical RMS", color=colors["Vertical"], edgecolor="black", linewidth=0.6)
    rects3 = ax1.bar(x1 + width, d3_rms1, width, label="3D RMS", color=colors["3D"], edgecolor="black", linewidth=0.6)

    ax1.set_title("10 KM Round 2 — RMS Displacements vs SPP Reference", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("RMS Displacement (meters)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=10, fontweight="bold")
    max_y1 = max(max(h_rms1), max(v_rms1), max(d3_rms1)) * 1.25
    ax1.set_ylim(0, max_y1)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=9)

    def annotate_bars(ax, rects):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}m",
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    annotate_bars(ax1, rects1)
    annotate_bars(ax1, rects2)
    annotate_bars(ax1, rects3)

    panel2_keys = [
        ("PPP-B2b vs L5", "PPP-B2b vs L5\n(Precision Consistency)"),
        ("Stage 1 Baseline vs Stage 2 ML", "Stage 1 → Stage 2 ML\n(Residual Correction)"),
        ("L5 vs Stage 2 ML", "L5 vs Stage 2 ML\n(ML Agreement)"),
    ]

    labels2 = [item[1] for item in panel2_keys]
    h_rms2 = [summary_map[item[0]]["H_RMS_m"] for item in panel2_keys]
    v_rms2 = [summary_map[item[0]]["V_RMS_m"] for item in panel2_keys]
    d3_rms2 = [summary_map[item[0]]["3D_RMS_m"] for item in panel2_keys]

    x2 = np.arange(len(labels2))

    rects4 = ax2.bar(x2 - width, h_rms2, width, label="Horizontal RMS", color=colors["Horizontal"], edgecolor="black", linewidth=0.6)
    rects5 = ax2.bar(x2, v_rms2, width, label="Vertical RMS", color=colors["Vertical"], edgecolor="black", linewidth=0.6)
    rects6 = ax2.bar(x2 + width, d3_rms2, width, label="3D RMS", color=colors["3D"], edgecolor="black", linewidth=0.6)

    ax2.set_title("Precision Signals & Model Residual Corrections", fontsize=12, fontweight="bold", pad=12)
    ax2.set_ylabel("RMS Metric (meters)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=9.5, fontweight="bold")
    max_y2 = max(max(h_rms2), max(v_rms2), max(d3_rms2)) * 1.25
    ax2.set_ylim(0, max_y2)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=9)

    annotate_bars(ax2, rects4)
    annotate_bars(ax2, rects5)
    annotate_bars(ax2, rects6)

    plt.tight_layout()

    out_files = [
        r2_dir / "10km_round2_rms_bar_chart.png",
        out_proc_dir / "10km_round2_rms_bar_chart.png",
        results_dir / "10km_round2_rms_bar_chart.png"
    ]

    for out_file in out_files:
        fig.savefig(out_file, dpi=300, bbox_inches="tight")
        print(f"  Saved bar chart -> {out_file}")

    plt.close(fig)
    print("\n[SUCCESS] 10 KM Round 2 Pipeline & Evaluation Complete.")


if __name__ == "__main__":
    run_pipeline_round2()
