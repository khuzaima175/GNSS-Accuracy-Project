"""
run_grand_master_pipeline.py

GRAND MASTER PRODUCTION PIPELINE (v2.0)
Multi-GNSS Inverse-Variance Physics Fusion + ML Height Residuals +
IMM-NHC Kinematic Tracking + RAIM Gating + RTS Optimal Smoothing

--------------------------------------------------------------------------
END-TO-END UNIFIED ARCHITECTURE
--------------------------------------------------------------------------
1. STAGE 0: Time Synchronization & 16 Inter-Stream / Kinematic Features
2. STAGE 1: 3D ECEF Inverse-Variance Physics Fusion (SPP + PPP-B2b + Dual L5)
3. STAGE 2: Pre-Trained Machine Learning Vertical Height Residual Correction
4. STAGE 3: Interacting Multiple Model (IMM) Filter with 3 Kinematic Modes
5. STAGE 4: Vehicle Non-Holonomic Constraints (NHC) & Zero Velocity Updates (ZUPT)
6. STAGE 5: Chi-Square (χ²) RAIM / FDE Anomaly Gating (NIS Mahalanobis Metric)
7. STAGE 6: Rauch-Tung-Striebel (RTS) Optimal Backward Smoothing (Post-Processing)

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python src/run_grand_master_pipeline.py <input_dataset_or_folder> [output_csv]
"""

import os
import sys
import argparse
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    getattr(sys.stdout, "reconfigure")(encoding="utf-8", errors="replace")

_CURR_DIR = str(Path(__file__).resolve().parent)
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
for p in [_CURR_DIR, _ROOT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd

try:
    from gnss_utils import (
        horizontal_distance_m,
        latlon_to_local_enu,
        local_enu_to_latlon,
        geodetic_to_ecef,
        ecef_to_geodetic
    )
    from kalman_imm_filter import imm_filter_track
    from kalman_nhc_zupt_filter import nhc_zupt_kalman_track
    from kalman_raim_gated import raim_gated_kalman_track
    from kalman_rts_smoother import rts_smooth_track
except ImportError:
    from production.src.gnss_utils import (
        horizontal_distance_m,
        latlon_to_local_enu,
        local_enu_to_latlon,
        geodetic_to_ecef,
        ecef_to_geodetic
    )
    from production.src.kalman_imm_filter import imm_filter_track
    from production.src.kalman_nhc_zupt_filter import nhc_zupt_kalman_track
    from production.src.kalman_raim_gated import raim_gated_kalman_track
    from production.src.kalman_rts_smoother import rts_smooth_track


def execute_grand_master_pipeline(input_csv, output_csv=None, accel_noise_std=2.0, enable_experimental_ml=False):
    """Processes any raw, aligned, or baseline GNSS dataset through the Grand Master pipeline."""
    print("=" * 80)
    print(" 🚀 EXECUTING GNSS GRAND MASTER UNIFIED PIPELINE (v2.0)")
    print("=" * 80)
    print(f"▶ Ingesting Dataset: {input_csv}")

    df = pd.read_csv(input_csv, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    n = len(df)
    print(f"  ✓ Synchronized Epochs: {n}")

    # =========================================================================
    # STAGE 1: ECEF INVERSE-VARIANCE PHYSICS FUSION
    # =========================================================================
    print("\n--- STAGE 1: ECEF Inverse-Variance Multi-Stream Physics Fusion ---")
    if "weighted_lat" in df.columns and "weighted_lon" in df.columns and "weighted_height" in df.columns:
        print("  ✓ Stage 1 Weighted Geodetic Baseline already assembled.")
        w_lat = df["weighted_lat"].to_numpy()
        w_lon = df["weighted_lon"].to_numpy()
        w_h   = df["weighted_height"].to_numpy()
    else:
        print("  • Computing Cartesian ECEF inverse-variance weighting (SPP, B2B, L5)...")
        spp_x, spp_y, spp_z = geodetic_to_ecef(df["spp_lat"].to_numpy(), df["spp_lon"].to_numpy(), df["spp_height"].to_numpy())
        b2b_x, b2b_y, b2b_z = geodetic_to_ecef(df["b2b_lat"].to_numpy(), df["b2b_lon"].to_numpy(), df["b2b_height"].to_numpy())
        l5_x,  l5_y,  l5_z  = geodetic_to_ecef(df["l5_lat"].to_numpy(),  df["l5_lon"].to_numpy(),  df["l5_height"].to_numpy())

        var_spp = np.full(n, 9.0)
        var_b2b = ((df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2)/3.0).clip(lower=1e-4).to_numpy() if "b2b_std_x" in df.columns else np.full(n, 0.25)
        var_l5  = ((df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)/3.0).clip(lower=1e-4).to_numpy() if "l5_std_x" in df.columns else np.full(n, 0.16)

        w_spp = 1.0 / var_spp
        w_b2b = 1.0 / var_b2b
        w_l5  = 1.0 / var_l5
        w_tot = w_spp + w_b2b + w_l5

        fx = (w_spp * spp_x + w_b2b * b2b_x + w_l5 * l5_x) / w_tot
        fy = (w_spp * spp_y + w_b2b * b2b_y + w_l5 * l5_y) / w_tot
        fz = (w_spp * spp_z + w_b2b * b2b_z + w_l5 * l5_z) / w_tot

        w_lat, w_lon, w_h = ecef_to_geodetic(fx, fy, fz)
        df["weighted_lat"] = w_lat
        df["weighted_lon"] = w_lon
        df["weighted_height"] = w_h

    # =========================================================================
    # STAGE 2: MACHINE LEARNING / HYBRID VERTICAL CORRECTION
    # =========================================================================
    print("\n--- STAGE 2: Machine Learning Vertical Residual Correction ---")
    if enable_experimental_ml:
        print("  [WARNING] Enabling Stage 2 ML Residual Correction (Experimental Research Module).")
        print("  Audited out-of-fold performance shows potential vertical degradation on unseen environments.")
        model_path = "models/production_v1/stage2_up.joblib"
        if os.path.exists(model_path):
            try:
                import joblib
                model_up = joblib.load(model_path)
                # Check if features are in df
                from train_fusion_model import FEATURE_COLUMNS
                if all(c in df.columns for c in FEATURE_COLUMNS):
                    X_feat = df[FEATURE_COLUMNS].fillna(0.0)
                    pred_up = model_up.predict(X_feat)
                    df["hybrid_height"] = w_h + pred_up
                    print(f"  ✓ Applied LightGBM Vertical Residual ML Model ({len(pred_up)} epochs adjusted).")
                else:
                    df["hybrid_height"] = w_h
                    print("  • Feature columns missing for Stage 2 ML; preserving physics Stage 1 height.")
            except Exception as e:
                df["hybrid_height"] = w_h
                print(f"  • ML model load bypassed ({e}); preserving physics height.")
        else:
            df["hybrid_height"] = w_h
            print("  • Pre-trained model not found; preserving physics Stage 1 height.")
    else:
        df["hybrid_height"] = w_h
        print("  • Stage 2 ML bypassed by default (Production Standard: Stage 1 Physics Baseline Height).")
        print("    Pass --enable-experimental-ml to evaluate research residual models.")

    # =========================================================================
    # STAGE 3 & 4: IMM MULTI-MODEL + VEHICLE NHC/ZUPT ESTIMATION
    # =========================================================================
    print("\n--- STAGE 3 & 4: IMM Dynamic Switching + Non-Holonomic Constraints (NHC) ---")
    ref_lat = w_lat[0]
    ref_lon = w_lon[0]
    ref_h   = df["hybrid_height"].iloc[0]

    east, north, up = latlon_to_local_enu(w_lat, w_lon, df["hybrid_height"].to_numpy(), ref_lat, ref_lon, ref_h)
    dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)

    # Measurement noise variance R
    if all(c in df.columns for c in ["b2b_std_x", "b2b_std_y", "b2b_std_z",
                                     "l5_std_x",  "l5_std_y",  "l5_std_z"]):
        var_b2b = (df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2) / 3.0
        var_l5  = (df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)  / 3.0
        r_var = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6)).to_numpy()
    else:
        r_var = np.full(n, 0.25)

    # Extract headings
    headings = df["heading_deg"].to_numpy() if "heading_deg" in df.columns else None

    # Execute IMM filter for mode identification
    imm_res = imm_filter_track(east, north, up, r_var, dt_arr)
    probs = imm_res["model_probs"]
    df["mode_straight_prob"] = probs[:, 0]
    df["mode_maneuver_prob"] = probs[:, 1]
    df["mode_cornering_prob"] = probs[:, 2]

    # Execute NHC + ZUPT Constrained Filter
    nhc_res = nhc_zupt_kalman_track(east, north, up, r_var, dt_arr, headings_deg=headings, accel_noise_std=accel_noise_std)
    df["nhc_active"] = nhc_res["nhc_active"]
    df["zupt_stopped"] = nhc_res["zupt_active"]

    # =========================================================================
    # STAGE 5: CHI-SQUARE RAIM / FDE ANOMALY GATING
    # =========================================================================
    print("\n--- STAGE 5: Chi-Square (χ²) RAIM / FDE Anomaly Gating ---")
    raim_res = raim_gated_kalman_track(east, north, up, r_var, dt_arr, accel_noise_std=accel_noise_std)
    df["raim_nis"] = raim_res["nis"]
    df["raim_gate_status"] = raim_res["gate_status"]  # 0=Nominal, 1=Soft, 2=Hard Reject

    nom_cnt = int(np.sum(df["raim_gate_status"] == 0))
    soft_cnt = int(np.sum(df["raim_gate_status"] == 1))
    hard_cnt = int(np.sum(df["raim_gate_status"] == 2))
    print(f"  ✓ RAIM Integrity Flags: Nominal={nom_cnt} ({100*nom_cnt/n:.1f}%) | "
          f"Soft Gated={soft_cnt} ({100*soft_cnt/n:.1f}%) | Hard Excluded={hard_cnt} ({100*hard_cnt/n:.1f}%)")

    # =========================================================================
    # STAGE 6: RTS OPTIMAL BACKWARD SMOOTHING
    # =========================================================================
    print("\n--- STAGE 6: Rauch-Tung-Striebel (RTS) Optimal Backward Smoothing ---")
    rts_res = rts_smooth_track(east, north, up, r_var, dt_arr, accel_noise_std=accel_noise_std)
    se, sn, su, sve, svn, svu = rts_res["rts"]

    m_lat, m_lon, m_h = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_h)
    df["master_lat"] = m_lat
    df["master_lon"] = m_lon
    df["master_height"] = m_h
    df["master_vel_east"] = sve
    df["master_vel_north"] = svn
    df["master_speed_mps"] = np.hypot(sve, svn)

    # =========================================================================
    # BENCHMARK EVALUATION (IF GROUND TRUTH IS PRESENT)
    # =========================================================================
    has_truth = ("truth_lat" in df.columns and "truth_lon" in df.columns)
    if has_truth:
        print("\n" + "=" * 80)
        print(" 🎯 GROUND TRUTH BENCHMARK VERIFICATION (vs NovAtel NRTK 2cm)")
        print("=" * 80)
        df["master_horizontal_error_m"] = [
            horizontal_distance_m(m_lat[i], m_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(n)
        ]
        df["master_vertical_error_m"] = (m_h - df["truth_height"]).abs()
        df["master_3d_error_m"] = np.sqrt(df["master_horizontal_error_m"]**2 + df["master_vertical_error_m"]**2)

        base_h = df["weighted_horizontal_error_m"] if "weighted_horizontal_error_m" in df.columns else df["master_horizontal_error_m"]
        mast_h = df["master_horizontal_error_m"]
        mast_v = df["master_vertical_error_m"]
        mast_3d = df["master_3d_error_m"]

        print(f"  • Horizontal Mean : Baseline = {base_h.mean():.3f} m  -> Master Pipeline = {mast_h.mean():.3f} m")
        print(f"  • Horizontal RMS  : Baseline = {np.sqrt((base_h**2).mean()):.3f} m  -> Master Pipeline = {np.sqrt((mast_h**2).mean()):.3f} m (🏆 {100*(1 - np.sqrt((mast_h**2).mean())/np.sqrt((base_h**2).mean())):+.2f}% Gain)")
        print(f"  • Vertical Mean   : {mast_v.mean():.3f} m | Vertical RMS: {np.sqrt((mast_v**2).mean()):.3f} m")
        print(f"  • 3D Position RMS : {np.sqrt((mast_3d**2).mean()):.3f} m")
        print(f"  • 95th Percentile : Horizontal = {np.percentile(mast_h, 95):.3f} m | 3D Position = {np.percentile(mast_3d, 95):.3f} m")

    # Save Output
    if output_csv is None:
        p = Path(input_csv)
        output_csv = str(p.parent / f"{p.stem}_grand_master_trajectory.csv")

    df.to_csv(output_csv, index=False)
    print(f"\n✓ Master Trajectory Saved: {output_csv}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Grand Master Multi-GNSS Fusion & Tracking Pipeline")
    parser.add_argument("input_csv", help="Path to input GNSS CSV dataset")
    parser.add_argument("-o", "--output", help="Optional output CSV path", default=None)
    parser.add_argument("--accel_noise", help="Process noise acceleration std (m/s^2)", type=float, default=2.0)
    parser.add_argument("--enable-experimental-ml", action="store_true", default=False,
                        help="Enable experimental Stage 2 ML vertical residual model (Research/Evaluation only)")
    args = parser.parse_args()

    execute_grand_master_pipeline(args.input_csv, args.output, accel_noise_std=args.accel_noise,
                                  enable_experimental_ml=args.enable_experimental_ml)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Default test run on Round 2
        default_file = "data/processed/Round2 1049-1057/round2_baseline_error.csv"
        if os.path.exists(default_file):
            execute_grand_master_pipeline(default_file)
        else:
            print("Usage: python src/run_grand_master_pipeline.py <input_csv> [output_csv]")
    else:
        main()
