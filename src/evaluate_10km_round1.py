"""
evaluate_10km_round1.py

Computes Horizontal, Vertical, and 3D error/displacement metrics (Mean, Median,
RMS, Std Dev, Min, Max, 95th Percentile) across all GNSS streams and model stages
for 10 KM Round 1.

Outputs:
  - 10 KM/Round 1/10km_round1_epoch_full_log.csv
  - 10 KM/Round 1/10km_round1_evaluation_summary.csv
  - data/processed/10KM_Round1/10km_round1_epoch_full_log.csv
  - data/processed/10KM_Round1/10km_round1_evaluation_summary.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def h_dist(lat1, lon1, lat2, lon2):
    _, _, d = GEOD.inv(lon1, lat1, lon2, lat2)
    return d


def h_dist_vec(lats1, lons1, lats2, lons2):
    return np.array([
        h_dist(a, b, c, d)
        for a, b, c, d in zip(lats1, lons1, lats2, lons2)
    ])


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


def evaluate_10km_round1():
    r1_dir = Path("10 KM/Round 1")
    out_dir = Path("data/processed/10KM_Round1")
    out_dir.mkdir(parents=True, exist_ok=True)

    traj_file = r1_dir / "final_corrected_trajectory.csv"
    if not traj_file.exists():
        print(f"[ERROR] Trajectory file not found: {traj_file}")
        sys.exit(1)

    df = pd.read_csv(traj_file, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    print("==================================================")
    print(" EVALUATING 10 KM ROUND 1 (839 ALIGNED EPOCHS)")
    print("==================================================")
    print(f"Total Epochs: {len(df)}")
    print(f"Time Range  : {df['timestamp_utc'].iloc[0]} to {df['timestamp_utc'].iloc[-1]}")

    # Build epoch-by-epoch log
    epoch_log = pd.DataFrame()
    epoch_log["timestamp_utc"] = df["timestamp_utc"]
    epoch_log["epoch_index"] = df.index + 1

    # Pairs to evaluate: (Reference, Target, Label)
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
        ref_lat = df[f"{ref_prefix}_lat"].to_numpy()
        ref_lon = df[f"{ref_prefix}_lon"].to_numpy()
        ref_h = df[f"{ref_prefix}_height"].to_numpy()

        tgt_lat = df[f"{tgt_prefix}_lat"].to_numpy()
        tgt_lon = df[f"{tgt_prefix}_lon"].to_numpy()
        tgt_h = df[f"{tgt_prefix}_height"].to_numpy()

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

    # Save to both folders
    for target_folder in [r1_dir, out_dir]:
        epoch_log.to_csv(target_folder / "10km_round1_epoch_full_log.csv", index=False)
        summary_df.to_csv(target_folder / "10km_round1_evaluation_summary.csv", index=False)
        print(f"Saved logs and evaluation summary -> {target_folder}")

    print("\n==========================================================================================")
    print(" 10 KM ROUND 1 — HORIZONTAL, VERTICAL & 3D METRICS (METERS)")
    print("==========================================================================================")
    print(summary_df.to_string(index=False))
    print("==========================================================================================\n")

    return epoch_log, summary_df


if __name__ == "__main__":
    evaluate_10km_round1()
