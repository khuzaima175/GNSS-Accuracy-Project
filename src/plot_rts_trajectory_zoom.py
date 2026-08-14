"""
plot_rts_trajectory_zoom.py

Generates high-resolution trajectory and error comparison visualizations
comparing:
1. Stage 1 Baseline (Raw inverse-variance fusion)
2. Forward Kalman Filter
3. RTS Backward Smoother
4. NRTK Ground Truth
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gnss_utils import latlon_to_local_enu

def main():
    r2_file = "data/processed/Round2 1049-1057/round2_rts_error.csv"
    if not os.path.exists(r2_file):
        print(f"Error: {r2_file} not found.")
        return

    df = pd.read_csv(r2_file)
    
    # Anchor to first epoch
    ref_lat, ref_lon, ref_h = df["truth_lat"].iloc[0], df["truth_lon"].iloc[0], df["truth_height"].iloc[0]

    # Convert coordinates to local ENU
    t_e, t_n, _ = latlon_to_local_enu(df["truth_lat"].to_numpy(), df["truth_lon"].to_numpy(), df["truth_height"].to_numpy(), ref_lat, ref_lon, ref_h)
    b_e, b_n, _ = latlon_to_local_enu(df["weighted_lat"].to_numpy(), df["weighted_lon"].to_numpy(), df["weighted_height"].to_numpy(), ref_lat, ref_lon, ref_h)
    f_e, f_n, _ = latlon_to_local_enu(df["kalman_forward_lat"].to_numpy(), df["kalman_forward_lon"].to_numpy(), df["kalman_forward_height"].to_numpy(), ref_lat, ref_lon, ref_h)
    s_e, s_n, _ = latlon_to_local_enu(df["rts_smooth_lat"].to_numpy(), df["rts_smooth_lon"].to_numpy(), df["rts_smooth_height"].to_numpy(), ref_lat, ref_lon, ref_h)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1.2, 1]})

    # 1. Trajectory Zoom
    # Select a dynamic turn segment (epochs 100 to 220)
    idx = slice(100, 220)
    ax1 = axes[0]
    ax1.plot(t_e[idx], t_n[idx], 'k-', lw=3, label='NovAtel NRTK Ground Truth (2cm)', zorder=4)
    ax1.scatter(b_e[idx], b_n[idx], color='#4A90E2', s=25, alpha=0.6, label='Stage 1 Physics Baseline', zorder=1)
    ax1.plot(f_e[idx], f_n[idx], color='#F5A623', lw=2, linestyle='--', label='Forward Kalman Filter', zorder=2)
    ax1.plot(s_e[idx], s_n[idx], color='#2ECC71', lw=2.5, label='RTS Optimal Smoother', zorder=3)

    ax1.set_xlabel('Local East (meters)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Local North (meters)', fontsize=12, fontweight='bold')
    ax1.set_title('Round 2 Trajectory Turn Segment: Phase Lag & Jitter Removal', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', frameon=True, facecolor='white')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.axis('equal')

    # 2. Time-series Instantaneous Horizontal Error
    ax2 = axes[1]
    time_s = np.arange(len(df))
    ax2.plot(time_s[idx], df["weighted_horizontal_error_m"].iloc[idx], color='#4A90E2', lw=1.5, alpha=0.7, label='Stage 1 Base Error')
    ax2.plot(time_s[idx], df["forward_horizontal_error_m"].iloc[idx], color='#F5A623', lw=1.8, linestyle='--', label='Forward Kalman Error')
    ax2.plot(time_s[idx], df["rts_horizontal_error_m"].iloc[idx], color='#2ECC71', lw=2.2, label='RTS Smoothed Error')

    ax2.set_xlabel('Epoch Time (seconds)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Horizontal Error (meters)', fontsize=12, fontweight='bold')
    ax2.set_title('Instantaneous Horizontal Error along Turn', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', frameon=True, facecolor='white')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.set_ylim(0, max(df["weighted_horizontal_error_m"].iloc[idx].max() * 1.15, 2.0))

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/rts_trajectory_zoom_comparison.png", dpi=300)
    plt.close()
    print("✓ Saved results/rts_trajectory_zoom_comparison.png")

if __name__ == "__main__":
    main()
