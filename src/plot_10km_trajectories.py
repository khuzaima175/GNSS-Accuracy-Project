"""
plot_10km_trajectories.py

Generates trajectory map visualizations for the unlabeled 10 KM testing drives
(10 KM Round 1 & 10 KM Round 2) comparing model readings:
  - Raw SPP GPS (basic receiver)
  - Stage 1 Inverse-Variance Physics Baseline
  - Stage 2 XGBoost ML Hybrid
  - Stage 3 Adaptive Kalman Filter

Outputs:
  - results/10km_round1_trajectory.png
  - results/10km_round2_trajectory.png
  - results/10km_combined_trajectories.png
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "figure.dpi": 150,
})

COLOURS = {
    "spp": "#e05252",        # Red
    "weighted": "#f39c12",   # Orange
    "corrected": "#9b59b6",  # Purple
    "kalman": "#3498db",     # Blue
}


def load_10km_data():
    r1_path = REPO_ROOT / "10 KM" / "Round 1" / "final_corrected_trajectory.csv"
    r2_path = REPO_ROOT / "10 KM" / "Round 2" / "final_corrected_trajectory.csv"

    drives = {}
    if r1_path.exists():
        drives[1] = pd.read_csv(r1_path)
    if r2_path.exists():
        drives[2] = pd.read_csv(r2_path)
    return drives


def plot_single_10km_drive(r_num, df, out_path):
    mean_lat = df["kalman_lat"].mean()
    aspect = 1.0 / np.cos(np.radians(mean_lat))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # 1. Geographic (Lat / Lon) with 1:1 Equal Aspect Ratio
    ax1.plot(df["spp_lon"], df["spp_lat"], 'o-', color=COLOURS["spp"], alpha=0.3, markersize=2, label="SPP Raw (Uncorrected GPS)", zorder=2)
    ax1.plot(df["weighted_lon"], df["weighted_lat"], '.-', color=COLOURS["weighted"], alpha=0.6, markersize=2.5, label="Stage 1 Physics Baseline", zorder=3)
    ax1.plot(df["corrected_lon"], df["corrected_lat"], 'x-', color=COLOURS["corrected"], alpha=0.6, markersize=2.5, label="Stage 2 ML Hybrid", zorder=4)
    ax1.plot(df["kalman_lon"], df["kalman_lat"], 's-', color=COLOURS["kalman"], linewidth=2, markersize=3, label="Stage 3 Kalman Filter", zorder=5)

    # Start and End points
    ax1.plot(df["kalman_lon"].iloc[0], df["kalman_lat"].iloc[0], 'g*', markersize=14, label="Start Point", zorder=6)
    ax1.plot(df["kalman_lon"].iloc[-1], df["kalman_lat"].iloc[-1], 'rX', markersize=12, label="End Point", zorder=6)

    ax1.set_aspect(aspect)
    ax1.set_xlabel("Longitude (deg)")
    ax1.set_ylabel("Latitude (deg)")
    ax1.set_title(f"10 KM Round {r_num} — Geographical Coordinates (1:1 Aspect)", fontweight="bold")
    ax1.legend(framealpha=0.9, fontsize=9)

    # 2. Local ENU Metric Projection (Meters from Start)
    lat0, lon0 = df["kalman_lat"].iloc[0], df["kalman_lon"].iloc[0]
    north_m = (df["kalman_lat"] - lat0) * 111320.0
    east_m = (df["kalman_lon"] - lon0) * 111320.0 * np.cos(np.radians(lat0))

    spp_north_m = (df["spp_lat"] - lat0) * 111320.0
    spp_east_m = (df["spp_lon"] - lon0) * 111320.0 * np.cos(np.radians(lat0))

    ax2.plot(spp_east_m, spp_north_m, 'o-', color=COLOURS["spp"], alpha=0.3, markersize=2, label="SPP Raw (m)", zorder=2)
    ax2.plot(east_m, north_m, 's-', color=COLOURS["kalman"], linewidth=2, markersize=3, label="Kalman Trajectory (m)", zorder=5)
    ax2.plot(0, 0, 'g*', markersize=14, label="Start (0,0)", zorder=6)
    ax2.plot(east_m.iloc[-1], north_m.iloc[-1], 'rX', markersize=12, label=f"End ({east_m.iloc[-1]:.0f}m, {north_m.iloc[-1]:.0f}m)", zorder=6)

    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("East (meters)")
    ax2.set_ylabel("North (meters)")
    ax2.set_title(f"10 KM Round {r_num} — Local Metric Trajectory (Meters)", fontweight="bold")
    ax2.legend(framealpha=0.9, fontsize=9)

    fig.suptitle(f"10 KM Testing Drive — Round {r_num} Model Readings ({len(df)} Epochs)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


def plot_combined_10km(drives, out_path):
    fig, axes = plt.subplots(1, len(drives), figsize=(7.5 * len(drives), 6.5))
    if len(drives) == 1:
        axes = [axes]

    for idx, r_num in enumerate(sorted(drives.keys())):
        ax = axes[idx]
        df = drives[r_num]
        mean_lat = df["kalman_lat"].mean()
        aspect = 1.0 / np.cos(np.radians(mean_lat))

        ax.plot(df["spp_lon"], df["spp_lat"], 'o-', color=COLOURS["spp"], alpha=0.35, markersize=2, label="SPP Raw", zorder=2)
        ax.plot(df["weighted_lon"], df["weighted_lat"], '.-', color=COLOURS["weighted"], alpha=0.7, markersize=2.5, label="Stage 1 Physics", zorder=3)
        ax.plot(df["corrected_lon"], df["corrected_lat"], 'x-', color=COLOURS["corrected"], alpha=0.7, markersize=2.5, label="Stage 2 ML Hybrid", zorder=4)
        ax.plot(df["kalman_lon"], df["kalman_lat"], 's-', color=COLOURS["kalman"], linewidth=1.8, markersize=3, label="Stage 3 Kalman Filter", zorder=5)

        ax.set_aspect(aspect)
        ax.set_xlabel("Longitude (deg)")
        ax.set_ylabel("Latitude (deg)")
        ax.set_title(f"10 KM Round {r_num} ({len(df)} Epochs - 1:1 Aspect)", fontweight="bold")
        ax.legend(framealpha=0.9, fontsize=9)

    fig.suptitle("Unlabeled 10 KM Field Testing Drives — Correct Geographical Aspect Ratio", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {out_path}")



def main():
    drives = load_10km_data()
    if not drives:
        print("[ERROR] No 10 KM drive data files found.")
        return

    for r_num, df in drives.items():
        out_path = RESULTS_DIR / f"10km_round{r_num}_trajectory.png"
        plot_single_10km_drive(r_num, df, out_path)

    combined_path = RESULTS_DIR / "10km_combined_trajectories.png"
    plot_combined_10km(drives, combined_path)


if __name__ == "__main__":
    main()
