"""
plot_20km_smoothed_trajectories.py

Plots the complete 20 KM Field Testing Dataset (10 KM Round 1 + 10 KM Round 2,
1,651 Total Synchronized Epochs) comparing:
1. Raw SPP GPS (5-15m error)
2. BeiDou-3 PPP-B2b
3. Dual-Frequency L5
4. Stage 1 Physics Inverse-Variance Fusion
5. Upgraded RTS Optimal Smoother & RAIM Gated Trajectory
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gnss_utils import latlon_to_local_enu

def main():
    r1_file = "10 KM/Round 1/10km_rts_smoothed_trajectory.csv"
    r2_file = "10 KM/Round 2/10km_rts_smoothed_trajectory.csv"

    if not (os.path.exists(r1_file) and os.path.exists(r2_file)):
        print("Error: 10 KM RTS smoothed files not found.")
        return

    df1 = pd.read_csv(r1_file)
    df2 = pd.read_csv(r2_file)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    drives = [
        {"title": "10 KM Round 1 Drive (839 Epochs, ~10 km)", "df": df1, "ax": axes[0]},
        {"title": "10 KM Round 2 Drive (812 Epochs, ~10 km)", "df": df2, "ax": axes[1]}
    ]

    for d in drives:
        df = d["df"]
        ax = d["ax"]

        ref_lat = df["spp_lat"].iloc[0]
        ref_lon = df["spp_lon"].iloc[0]
        ref_h   = df["spp_height"].iloc[0]

        # Convert streams to local ENU
        spp_e, spp_n, _ = latlon_to_local_enu(df["spp_lat"].to_numpy(), df["spp_lon"].to_numpy(), df["spp_height"].to_numpy(), ref_lat, ref_lon, ref_h)
        b2b_e, b2b_n, _ = latlon_to_local_enu(df["b2b_lat"].to_numpy(), df["b2b_lon"].to_numpy(), df["b2b_height"].to_numpy(), ref_lat, ref_lon, ref_h)
        l5_e,  l5_n,  _ = latlon_to_local_enu(df["l5_lat"].to_numpy(),  df["l5_lon"].to_numpy(),  df["l5_height"].to_numpy(),  ref_lat, ref_lon, ref_h)
        rts_e, rts_n, _ = latlon_to_local_enu(df["rts_smooth_lat"].to_numpy(), df["rts_smooth_lon"].to_numpy(), df["rts_smooth_height"].to_numpy(), ref_lat, ref_lon, ref_h)

        # Plot
        ax.plot(spp_e, spp_n, color="#E74C3C", lw=1.2, alpha=0.4, label="Raw SPP GPS (Jittery / Multi-Meter)")
        ax.plot(b2b_e, b2b_n, color="#9B59B6", lw=1.5, alpha=0.6, label="BeiDou-3 PPP-B2b")
        ax.plot(l5_e,  l5_n,  color="#3498DB", lw=1.5, alpha=0.7, label="Dual-Frequency L5")
        ax.plot(rts_e, rts_n, color="#2ECC71", lw=2.5, label="Upgraded RTS Smoothed Path", zorder=5)

        ax.set_xlabel("Local East (meters)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Local North (meters)", fontsize=11, fontweight="bold")
        ax.set_title(d["title"], fontsize=13, fontweight="bold")
        ax.legend(loc="best", frameon=True, facecolor="white")
        ax.axis("equal")
        ax.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Complete 20 KM Testing Dataset (10 KM Round 1 + Round 2 = 1,651 Epochs)\nUpgraded RTS Smoother Trajectory Tracking",
                 fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/20km_combined_rts_trajectories.png", dpi=300)
    plt.close()
    print("✓ Saved results/20km_combined_rts_trajectories.png")

if __name__ == "__main__":
    main()
