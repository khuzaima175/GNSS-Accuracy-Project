"""
stress_test_tunnel_blackout.py

COMPLETE GNSS TUNNEL & SATELLITE BLACKOUT DEAD-RECKONING STRESS-TESTER

Simulates complete 100% loss of all GNSS signals (SPP, PPP-B2b, Dual L5)
across 5s, 15s, 30s, and 60s blackout windows starting one-third into the
benchmark drive (actual distance traveled is computed from NRTK truth; in
Round 2 this window falls on a stationary stop, 0 m moved).

Compares:
1. Raw GNSS (Lost / Freezes / Teleports)
2. Real-Time Forward Kinematic Dead-Reckoning (Propagating State & Covariance)
3. RTS Backward-Forward Smoother (Two-Point Boundary Interpolation using Exit Fix)
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon

TUNNEL_DURATIONS = [5, 15, 30, 60]  # seconds


def simulate_tunnel_traversal(df, start_idx=100, tunnel_duration_s=15, accel_noise_std=2.0):
    """Simulates complete GNSS blackout where no measurements exist during the tunnel window."""
    n = len(df)
    end_idx = min(start_idx + tunnel_duration_s, n)

    ref_lat = df["weighted_lat"].iloc[0]
    ref_lon = df["weighted_lon"].iloc[0]
    ref_h   = df["weighted_height"].iloc[0]

    # Convert ground truth & Stage 1 measurements to local ENU
    east, north, up = latlon_to_local_enu(
        df["weighted_lat"].to_numpy(),
        df["weighted_lon"].to_numpy(),
        df["weighted_height"].to_numpy(),
        ref_lat, ref_lon, ref_h
    )

    t_east, t_north, t_up = latlon_to_local_enu(
        df["truth_lat"].to_numpy(),
        df["truth_lon"].to_numpy(),
        df["truth_height"].to_numpy(),
        ref_lat, ref_lon, ref_h
    )

    dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)

    # Base measurement variance
    if all(c in df.columns for c in ["b2b_std_x", "b2b_std_y", "b2b_std_z",
                                     "l5_std_x",  "l5_std_y",  "l5_std_z"]):
        var_b2b = (df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2) / 3.0
        var_l5  = (df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)  / 3.0
        r_var = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6)).to_numpy()
    else:
        r_var = np.full(n, 0.5)

    state_dim = 6
    obs_dim = 3
    H = np.zeros((obs_dim, state_dim))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    x_pred = np.zeros((n, state_dim))
    P_pred = np.zeros((n, state_dim, state_dim))
    x_filt = np.zeros((n, state_dim))
    P_filt = np.zeros((n, state_dim, state_dim))
    F_mats = np.zeros((n, state_dim, state_dim))
    sigma_history = np.zeros(n)

    # Initial state
    x_init = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_init = np.eye(state_dim) * 10.0

    x_filt[0] = x_init
    P_filt[0] = P_init
    x_pred[0] = x_init
    P_pred[0] = P_init
    F_mats[0] = np.eye(state_dim)

    q = accel_noise_std ** 2

    # --- 1. FORWARD PASS WITH ZERO-MEASUREMENT TUNNEL BLACKOUT ---
    for k in range(1, n):
        dt = dt_arr[k]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0

        F = np.eye(state_dim)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F_mats[k] = F

        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        Q = np.zeros((state_dim, state_dim))
        for p_idx, v_idx in [(0, 3), (1, 4), (2, 5)]:
            Q[p_idx, p_idx] = (dt4 / 4.0) * q
            Q[p_idx, v_idx] = (dt3 / 2.0) * q
            Q[v_idx, p_idx] = (dt3 / 2.0) * q
            Q[v_idx, v_idx] = dt2 * q

        # Predict forward
        x_p = F @ x_filt[k - 1]
        P_p = F @ P_filt[k - 1] @ F.T + Q
        x_pred[k] = x_p
        P_pred[k] = P_p

        in_tunnel = (start_idx <= k < end_idx)

        if in_tunnel:
            # INSIDE TUNNEL: No GNSS fix exists. Pure kinematic dead reckoning propagation.
            x_filt[k] = x_p
            P_filt[k] = P_p
        else:
            # OUTSIDE TUNNEL: Standard Kalman measurement update
            z = np.array([east[k], north[k], up[k]])
            R = np.eye(obs_dim) * max(r_var[k], 1e-6)
            y = z - H @ x_p
            S = H @ P_p @ H.T + R
            try:
                K = P_p @ H.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                K = P_p @ H.T @ np.linalg.pinv(S)

            x_filt[k] = x_p + K @ y
            P_filt[k] = (np.eye(state_dim) - K @ H) @ P_p

        # 1-sigma positional uncertainty (sqrt(trace(P_pos)))
        sigma_history[k] = np.sqrt(P_filt[k, 0, 0] + P_filt[k, 1, 1])

    # --- 2. BACKWARD RTS SMOOTHING (INTERPOLATING ACROSS TUNNEL) ---
    x_smooth = np.zeros((n, state_dim))
    P_smooth = np.zeros((n, state_dim, state_dim))

    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for k in range(n - 2, -1, -1):
        F_next = F_mats[k + 1]
        P_p_next = P_pred[k + 1]

        try:
            inv_P_p_next = np.linalg.inv(P_p_next)
        except np.linalg.LinAlgError:
            inv_P_p_next = np.linalg.pinv(P_p_next)

        C_k = P_filt[k] @ F_next.T @ inv_P_p_next
        x_smooth[k] = x_filt[k] + C_k @ (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = P_filt[k] + C_k @ (P_smooth[k + 1] - P_p_next) @ C_k.T

    # Convert back to lat/lon
    f_lat, f_lon, _ = local_enu_to_latlon(x_filt[:, 0], x_filt[:, 1], x_filt[:, 2], ref_lat, ref_lon, ref_h)
    s_lat, s_lon, _ = local_enu_to_latlon(x_smooth[:, 0], x_smooth[:, 1], x_smooth[:, 2], ref_lat, ref_lon, ref_h)

    # Compute errors vs Truth
    f_err = np.array([horizontal_distance_m(f_lat[i], f_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i]) for i in range(n)])
    s_err = np.array([horizontal_distance_m(s_lat[i], s_lon[i], df["truth_lat"].iloc[i], df["truth_lon"].iloc[i]) for i in range(n)])

    return {
        "forward_err": f_err,
        "rts_err": s_err,
        "sigma": sigma_history,
        "x_filt": x_filt,
        "x_smooth": x_smooth,
        "truth_enu": (t_east, t_north, t_up),
        "start_idx": start_idx,
        "end_idx": end_idx
    }


def run_tunnel_stress_suite(round_csv, round_name="Round 2 Benchmark"):
    df = pd.read_csv(round_csv, parse_dates=["timestamp_utc"])
    n = len(df)
    start_idx = n // 3  # Start tunnel 1/3 into the drive

    print("=" * 80)
    print(f" 🕳️ TUNNEL & COMPLETE GNSS BLACKOUT STRESS SUITE: {round_name}")
    print("=" * 80)

    results = []

    for dur in TUNNEL_DURATIONS:
        out = simulate_tunnel_traversal(df, start_idx=start_idx, tunnel_duration_s=dur, accel_noise_std=2.0)
        end_idx = out["end_idx"]
        tun_slice = slice(start_idx, end_idx)

        f_err = out["forward_err"][tun_slice]
        s_err = out["rts_err"][tun_slice]

        # Key Metrics
        tunnel_len_s = dur
        f_mean_err   = float(np.mean(f_err))
        f_max_err    = float(np.max(f_err))
        f_exit_err   = float(f_err[-1])

        s_mean_err   = float(np.mean(s_err))
        s_max_err    = float(np.max(s_err))
        s_exit_err   = float(s_err[-1])

        drift_rate_mps = f_exit_err / dur  # Drift in meters per second of outage
        actual_dist_m = float(sum(
            horizontal_distance_m(df["truth_lat"].iloc[i], df["truth_lon"].iloc[i],
                                  df["truth_lat"].iloc[i + 1], df["truth_lon"].iloc[i + 1])
            for i in range(start_idx, max(start_idx, end_idx - 1))
        ))

        print(f"▶ Blackout Duration: {dur:2d}s (Epochs {start_idx} -> {end_idx}, Actual Path: {actual_dist_m:.1f} m)")
        print(f"  • Forward Dead-Reckon : Mean Err = {f_mean_err:.2f} m | Exit Err = {f_exit_err:.2f} m | Drift Rate = {drift_rate_mps:.3f} m/s")
        print(f"  • RTS Smoothed Interp : Mean Err = {s_mean_err:.2f} m | Max Err  = {s_max_err:.2f} m | Exit Recovery = {s_exit_err:.2f} m")
        print(f"  🏆 Post-Process RTS Error Reduction: {100 * (1 - s_mean_err / f_mean_err):+.1f}%")

        results.append({
            "Tunnel Duration (s)": dur,
            "Actual Path (m)": actual_dist_m,
            "Forward Mean Error (m)": f_mean_err,
            "Forward Exit Error (m)": f_exit_err,
            "Forward Max Drift (m)": f_max_err,
            "Drift Rate (m/s)": drift_rate_mps,
            "RTS Interpolated Mean (m)": s_mean_err,
            "RTS Interpolated Max (m)": s_max_err,
            "RTS Improvement (%)": 100 * (1 - s_mean_err / f_mean_err)
        })

    res_df = pd.DataFrame(results)
    os.makedirs("results", exist_ok=True)
    res_df.to_csv("results/tunnel_stress_test_summary.csv", index=False)
    print(f"\n✓ Saved results/tunnel_stress_test_summary.csv")

    plot_tunnel_analysis(df, start_idx=start_idx, duration_s=30)
    return res_df


def plot_tunnel_analysis(df, start_idx=120, duration_s=30):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    out = simulate_tunnel_traversal(df, start_idx=start_idx, tunnel_duration_s=duration_s, accel_noise_std=2.0)
    n = len(df)
    end_idx = out["end_idx"]
    time_s = np.arange(n)

    t_e, t_n, _ = out["truth_enu"]
    f_e, f_n = out["x_filt"][:, 0], out["x_filt"][:, 1]
    s_e, s_n = out["x_smooth"][:, 0], out["x_smooth"][:, 1]

    # 1. 2D Trajectory Underground Map
    ax1 = axes[0, 0]
    zoom_slice = slice(max(0, start_idx - 15), min(n, end_idx + 25))
    ax1.plot(t_e[zoom_slice], t_n[zoom_slice], "k-", lw=3.5, label="NRTK Ground Truth (Road Centerline)", zorder=4)
    ax1.plot(f_e[zoom_slice], f_n[zoom_slice], color="#E74C3C", lw=2.5, linestyle="--", label="Forward Dead-Reckoning (Real-Time)", zorder=2)
    ax1.plot(s_e[zoom_slice], s_n[zoom_slice], color="#2ECC71", lw=2.5, label="RTS Optimal Smoother (Post-Processed)", zorder=3)

    # Highlight Tunnel Entry and Exit points
    ax1.scatter([t_e[start_idx]], [t_n[start_idx]], color="#F39C12", s=100, marker="o", label="Tunnel Entry (Signal Lost)", zorder=5)
    ax1.scatter([t_e[end_idx-1]], [t_n[end_idx-1]], color="#27AE60", s=100, marker="s", label="Tunnel Exit (Re-acquired)", zorder=5)

    actual_path_30 = float(sum(
        horizontal_distance_m(df["truth_lat"].iloc[i], df["truth_lon"].iloc[i],
                              df["truth_lat"].iloc[i + 1], df["truth_lon"].iloc[i + 1])
        for i in range(start_idx, max(start_idx, end_idx - 1))
    ))
    path_tag = "Stationary Stop, 0 m Moved" if actual_path_30 < 1.0 else f"{actual_path_30:.0f} m Traveled"
    ax1.set_xlabel("Local East (meters)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Local North (meters)", fontsize=11, fontweight="bold")
    ax1.set_title(f"{duration_s}s Blackout Drift Map ({path_tag})", fontsize=12, fontweight="bold")
    ax1.legend(loc="best", frameon=True, facecolor="white")
    ax1.axis("equal")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # 2. Time-series Horizontal Error
    ax2 = axes[0, 1]
    ax2.plot(time_s, out["forward_err"], color="#E74C3C", lw=2, label="Forward Dead-Reckoning Drift")
    ax2.plot(time_s, out["rts_err"], color="#2ECC71", lw=2.5, label="RTS Backward-Forward Smoothed Error")
    ax2.axvspan(start_idx, end_idx, color="#E74C3C", alpha=0.15, label="30-Second Blackout Tunnel Window")

    ax2.set_xlabel("Epoch Time (seconds)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Horizontal Error (meters)", fontsize=11, fontweight="bold")
    ax2.set_title("Horizontal Position Error during Complete Blackout", fontsize=12, fontweight="bold")
    ax2.set_xlim(start_idx - 15, end_idx + 25)
    ax2.set_ylim(0, max(out["forward_err"][start_idx:end_idx].max() * 1.2, 5.0))
    ax2.legend(loc="upper right", frameon=True, facecolor="white")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # 3. Kalman 1-Sigma Uncertainty Envelope (Conservative under unbounded σ_a = 2.0 m/s²)
    ax3 = axes[1, 0]
    exit_sigma = float(out["sigma"][end_idx - 1])
    exit_drift = float(out["forward_err"][end_idx - 1])
    ratio = exit_sigma / max(exit_drift, 1e-6)
    ax3.plot(time_s, out["sigma"], color="#8E44AD", lw=2,
             label="Filter 1-σ Position Uncertainty (√(P_EE+P_NN), m)")
    ax3.axvspan(start_idx, end_idx, color="#E74C3C", alpha=0.15,
                label=f"Blackout Window (Exit σ={exit_sigma:.0f} m vs. {exit_drift:.2f} m drift)")

    ax3.set_xlabel("Epoch Time (seconds)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Position Uncertainty σ (meters)", fontsize=11, fontweight="bold")
    ax3.set_title(f"1-σ Uncertainty Envelope (~{ratio:.0f}× Conservative, σ_a=2 m/s²)",
                  fontsize=12, fontweight="bold")
    ax3.set_xlim(start_idx - 15, end_idx + 25)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9)
    ax3.grid(True, linestyle=":", alpha=0.6)

    # 4. Bar Chart Comparison across Tunnel Durations
    ax4 = axes[1, 1]
    res_df = pd.read_csv("results/tunnel_stress_test_summary.csv")
    durs = res_df["Tunnel Duration (s)"]
    f_exit = res_df["Forward Exit Error (m)"]
    r_max  = res_df["RTS Interpolated Max (m)"]

    x = np.arange(len(durs))
    w = 0.35

    ax4.bar(x - w/2, f_exit, w, label="Forward Real-Time Exit Error", color="#E74C3C", alpha=0.9)
    ax4.bar(x + w/2, r_max,  w, label="RTS Post-Process Max Error", color="#2ECC71", alpha=0.9)

    ax4.set_xlabel("Blackout Duration & Actual Path Traveled", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Error at Exit / Peak (meters)", fontsize=11, fontweight="bold")
    ax4.set_title("Drift vs Outage Duration (5s to 60s)", fontsize=12, fontweight="bold")
    ax4.set_xticks(x)
    actual_paths = res_df["Actual Path (m)"] if "Actual Path (m)" in res_df.columns else [0.0] * len(durs)
    ax4.set_xticklabels(
        [f"{int(d)}s\n(0 m, stop)" if p < 1.0 else f"{int(d)}s\n({p:.0f} m)" for d, p in zip(durs, actual_paths)],
        fontsize=10, fontweight="bold"
    )
    ax4.legend(loc="upper left", frameon=True, facecolor="white")
    ax4.grid(True, linestyle=":", alpha=0.6)

    for bar in ax4.patches:
        h = bar.get_height()
        ax4.annotate(f"{h:.1f}m",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("results/tunnel_stress_test_analysis.png", dpi=300)
    plt.close()
    print(f"✓ Saved results/tunnel_stress_test_analysis.png")


if __name__ == "__main__":
    round2_csv = "data/processed/Round2 1049-1057/round2_baseline_error.csv"
    if os.path.exists(round2_csv):
        run_tunnel_stress_suite(round2_csv, "Round 2 Benchmark")
    else:
        print(f"Error: {round2_csv} not found.")
