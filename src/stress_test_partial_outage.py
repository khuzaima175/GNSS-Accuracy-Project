"""
stress_test_partial_outage.py

SYNTHETIC GNSS SIGNAL DEGRADATION & STREAM OUTAGE STRESS-TESTER

Simulates the loss of high-accuracy precision streams (Dual L5, BeiDou PPP-B2b)
across realistic operational scenarios:
1. Scenario A: Loss of Dual-Frequency L5 (Falling back to B2b + SPP)
2. Scenario B: Loss of PPP-B2b (Falling back to L5 + SPP)
3. Scenario C: Severe Degradation - Loss of BOTH L5 & B2b (Only Raw SPP available)

Evaluates durations: 5s, 15s, 30s, 60s
Benchmarks resilience across NRTK Ground-Truth Calibration Drives.
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gnss_utils import horizontal_distance_m, geodetic_to_ecef, ecef_to_geodetic
from kalman_rts_smoother import rts_smooth_track
from gnss_utils import latlon_to_local_enu, local_enu_to_latlon

DURATIONS = [5, 15, 30, 60]  # seconds of continuous outage


def simulate_inverse_variance_outage(df, drop_l5=False, drop_b2b=False, start_idx=50, duration_s=15):
    """Simulates inverse-variance ECEF fusion with specified streams dropped during an outage window."""
    n = len(df)
    out_lat = np.zeros(n)
    out_lon = np.zeros(n)
    out_height = np.zeros(n)
    out_var = np.zeros(n)

    # Extract coordinates & variances
    spp_x, spp_y, spp_z = geodetic_to_ecef(df["spp_lat"].to_numpy(), df["spp_lon"].to_numpy(), df["spp_height"].to_numpy())
    b2b_x, b2b_y, b2b_z = geodetic_to_ecef(df["b2b_lat"].to_numpy(), df["b2b_lon"].to_numpy(), df["b2b_height"].to_numpy())
    l5_x,  l5_y,  l5_z  = geodetic_to_ecef(df["l5_lat"].to_numpy(),  df["l5_lon"].to_numpy(),  df["l5_height"].to_numpy())

    if all(c in df.columns for c in ["spp_std_x", "spp_std_y", "spp_std_z"]):
        var_spp = ((df["spp_std_x"]**2 + df["spp_std_y"]**2 + df["spp_std_z"]**2) / 3.0).clip(lower=0.1).to_numpy()
    else:
        var_spp = np.full(n, 9.0)  # SPP ~3.0m std -> 9.0 m^2 variance

    var_b2b = ((df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2) / 3.0).clip(lower=1e-4).to_numpy()
    var_l5  = ((df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)  / 3.0).clip(lower=1e-4).to_numpy()


    end_idx = min(start_idx + duration_s, n)

    for i in range(n):
        in_outage = (start_idx <= i < end_idx)

        # Active streams at epoch i
        use_spp = True
        use_b2b = not (in_outage and drop_b2b)
        use_l5  = not (in_outage and drop_l5)

        w_sum = 0.0
        wx, wy, wz = 0.0, 0.0, 0.0

        if use_spp:
            w = 1.0 / var_spp[i]
            w_sum += w
            wx += w * spp_x[i]
            wy += w * spp_y[i]
            wz += w * spp_z[i]

        if use_b2b:
            w = 1.0 / var_b2b[i]
            w_sum += w
            wx += w * b2b_x[i]
            wy += w * b2b_y[i]
            wz += w * b2b_z[i]

        if use_l5:
            w = 1.0 / var_l5[i]
            w_sum += w
            wx += w * l5_x[i]
            wy += w * l5_y[i]
            wz += w * l5_z[i]

        f_x = wx / w_sum
        f_y = wy / w_sum
        f_z = wz / w_sum

        lat_deg, lon_deg, h_m = ecef_to_geodetic(f_x, f_y, f_z)
        out_lat[i] = lat_deg
        out_lon[i] = lon_deg
        out_height[i] = h_m
        out_var[i] = 1.0 / w_sum

    return out_lat, out_lon, out_height, out_var


def run_outage_stress_test(round_csv, round_name="Round 2"):
    df = pd.read_csv(round_csv, parse_dates=["timestamp_utc"])
    n = len(df)
    start_idx = n // 3  # Inject outage 1/3 into the drive

    scenarios = [
        {"name": "Scenario A: Drop L5 (B2B + SPP)", "drop_l5": True, "drop_b2b": False},
        {"name": "Scenario B: Drop B2B (L5 + SPP)", "drop_l5": False, "drop_b2b": True},
        {"name": "Scenario C: Drop BOTH L5 & B2B (SPP Only)", "drop_l5": True, "drop_b2b": True}
    ]

    results = []

    print(f"\n================================================================================")
    print(f" 📡 PARTIAL SIGNAL OUTAGE STRESS TEST: {round_name} (Total Epochs: {n})")
    print(f"================================================================================")

    for sc in scenarios:
        print(f"\n--- {sc['name']} ---")
        for dur in DURATIONS:
            # 1. Physics Stage 1 with synthetic outage
            deg_lat, deg_lon, deg_h, deg_var = simulate_inverse_variance_outage(
                df, drop_l5=sc["drop_l5"], drop_b2b=sc["drop_b2b"],
                start_idx=start_idx, duration_s=dur
            )

            # Compute Stage 1 Degraded Error
            h_err_stage1 = np.array([
                horizontal_distance_m(deg_lat[i], deg_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
                for i in range(n)
            ])

            # 2. RTS Smoother across the degraded trajectory
            ref_lat, ref_lon, ref_h = deg_lat[0], deg_lon[0], deg_h[0]
            e, n_enu, u = latlon_to_local_enu(deg_lat, deg_lon, deg_h, ref_lat, ref_lon, ref_h)
            dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)

            res = rts_smooth_track(e, n_enu, u, deg_var, dt_arr, accel_noise_std=2.0)
            se, sn, su, _, _, _ = res["rts"]
            s_lat, s_lon, _ = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_h)

            h_err_rts = np.array([
                horizontal_distance_m(s_lat[i], s_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
                for i in range(n)
            ])

            # Focus specifically on the outage window
            end_idx = min(start_idx + dur, n)
            window_slice = slice(start_idx, end_idx)

            window_base_mean = float(np.mean(h_err_stage1[window_slice]))
            window_rts_mean  = float(np.mean(h_err_rts[window_slice]))
            window_base_max  = float(np.max(h_err_stage1[window_slice]))
            window_rts_max   = float(np.max(h_err_rts[window_slice]))

            # Entire drive RMS
            full_base_rms = float(np.sqrt(np.mean(h_err_stage1**2)))
            full_rts_rms  = float(np.sqrt(np.mean(h_err_rts**2)))

            print(f"  Duration: {dur:2d}s | Outage Window Mean Error: Base = {window_base_mean:.2f}m -> RTS = {window_rts_mean:.2f}m "
                  f"| Max Spike: {window_base_max:.2f}m -> {window_rts_max:.2f}m | Gain: {100*(1-window_rts_mean/window_base_mean):+.1f}%")

            results.append({
                "Scenario": sc["name"],
                "Outage Duration (s)": dur,
                "Window Base Mean (m)": window_base_mean,
                "Window RTS Mean (m)": window_rts_mean,
                "Window Base Max (m)": window_base_max,
                "Window RTS Max (m)": window_rts_max,
                "RTS Error Reduction (%)": 100 * (1 - window_rts_mean / window_base_mean),
                "Full Drive Base RMS (m)": full_base_rms,
                "Full Drive RTS RMS (m)": full_rts_rms
            })

    res_df = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)
    res_df.to_csv("results/stress_test_partial_outage_summary.csv", index=False)
    print(f"\n✓ Saved results/stress_test_partial_outage_summary.csv")

    plot_outage_stress_test(df, start_idx=start_idx, duration_s=30)
    return res_df


def plot_outage_stress_test(df, start_idx=120, duration_s=30):
    """Plots a 30s severe outage (Drop L5 + B2B) and demonstrates RTS recovery."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    n = len(df)
    end_idx = start_idx + duration_s

    # Nominal Clean Stage 1 baseline error
    nom_lat, nom_lon, nom_h, nom_var = simulate_inverse_variance_outage(df, False, False, start_idx, duration_s)
    nom_err = np.array([
        horizontal_distance_m(nom_lat[i], nom_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
        for i in range(n)
    ])

    # Severe Outage (Drop L5 + B2B)
    deg_lat, deg_lon, deg_h, deg_var = simulate_inverse_variance_outage(df, True, True, start_idx, duration_s)
    deg_err = np.array([
        horizontal_distance_m(deg_lat[i], deg_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
        for i in range(n)
    ])

    # RTS Smoother on degraded stream
    ref_lat, ref_lon, ref_h = deg_lat[0], deg_lon[0], deg_h[0]
    e, n_enu, u = latlon_to_local_enu(deg_lat, deg_lon, deg_h, ref_lat, ref_lon, ref_h)
    dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)
    res = rts_smooth_track(e, n_enu, u, deg_var, dt_arr, accel_noise_std=2.0)
    se, sn, su, _, _, _ = res["rts"]
    s_lat, s_lon, _ = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_h)
    rts_err = np.array([
        horizontal_distance_m(s_lat[i], s_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
        for i in range(n)
    ])

    time_s = np.arange(n)

    # Subplot 1: Error Timeline
    ax1 = axes[0]
    ax1.plot(time_s, nom_err, color="#2ECC71", lw=2, label="Nominal Triple-Stream Baseline (~0.5m)")
    ax1.plot(time_s, deg_err, color="#E74C3C", lw=2, label="Degraded Stream (L5 & B2B Lost -> SPP Only)")
    ax1.plot(time_s, rts_err, color="#3498DB", lw=2.5, linestyle="--", label="RTS Kinematic Smoother Recovery")

    ax1.axvspan(start_idx, end_idx, color="#E74C3C", alpha=0.15, label=f"30-Second Precision Outage Window")
    ax1.set_ylabel("Horizontal Error (meters)", fontsize=11, fontweight="bold")
    ax1.set_title("GNSS Precision Stream Outage (30s Fallback to SPP) & RTS Recovery", fontsize=13, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Subplot 2: Active Stream Weights
    ax2 = axes[1]
    if all(c in df.columns for c in ["spp_std_x", "spp_std_y", "spp_std_z"]):
        w_spp = 1.0 / (((df["spp_std_x"]**2 + df["spp_std_y"]**2 + df["spp_std_z"]**2)/3.0).clip(lower=0.1))
    else:
        w_spp = np.full(n, 1.0 / 9.0)  # SPP ~ 3m std
    w_b2b = 1.0 / (((df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2)/3.0).clip(lower=1e-4))
    w_l5  = 1.0 / (((df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)/3.0).clip(lower=1e-4))


    # Zero weights during outage
    w_b2b_deg = w_b2b.copy()
    w_l5_deg = w_l5.copy()
    w_b2b_deg[start_idx:end_idx] = 0
    w_l5_deg[start_idx:end_idx] = 0

    tot_w = w_spp + w_b2b_deg + w_l5_deg
    pct_spp = 100 * w_spp / tot_w
    pct_b2b = 100 * w_b2b_deg / tot_w
    pct_l5  = 100 * w_l5_deg / tot_w

    ax2.stackplot(time_s, pct_l5, pct_b2b, pct_spp, labels=["Dual L5 Weight (%)", "PPP-B2b Weight (%)", "SPP Weight (%)"],
                  colors=["#3498DB", "#9B59B6", "#E67E22"], alpha=0.85)

    ax2.axvspan(start_idx, end_idx, color="black", alpha=0.1)
    ax2.set_xlabel("Epoch Time (seconds)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Stream Weight (%)", fontsize=11, fontweight="bold")
    ax2.set_title("Real-Time Dynamic Sensor Fusion Weight Re-Allocation", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 100)
    ax2.legend(loc="lower right", frameon=True, facecolor="white")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/stress_test_partial_outage_analysis.png", dpi=300)
    plt.close()
    print(f"✓ Saved results/stress_test_partial_outage_analysis.png")


if __name__ == "__main__":
    round2_csv = "data/processed/Round2 1049-1057/round2_baseline_error.csv"
    if os.path.exists(round2_csv):
        run_outage_stress_test(round2_csv, "Round 2 Benchmark")
    else:
        print(f"Error: {round2_csv} not found.")

