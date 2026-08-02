"""
plot_mapmatch_gains.py

Generates evaluation charts showing Map Matching performance improvements:
  1. mapmatch_gains.png - Horizontal RMS & Median comparison across rounds
  2. mapmatch_trajectory_comparison.png - Lat/Lon trajectory snapping visualization

Usage:
    python src/plot_mapmatch_gains.py
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    "baseline": "#f39c12",   # Orange
    "kalman": "#3498db",     # Blue
    "mapmatched": "#2ecc71"  # Emerald Green
}

LABELS = {
    "spp": "SPP (Basic)",
    "baseline": "Weighted Baseline",
    "kalman": "Adaptive Kalman",
    "mapmatched": "HMM Map-Matched (Option B)"
}


def load_round_errors():
    rounds_data = {}
    
    round_paths = [
        (1, "data/processed/Round1 1026-1035"),
        (2, "data/processed/Round2 1049-1057"),
        (3, "data/processed/Round3 1105-1111")
    ]

    for r, folder in round_paths:
        mapmatched_csv = os.path.join(folder, f"round{r}_mapmatched_error.csv")
        if not os.path.exists(mapmatched_csv):
            continue
            
        df = pd.read_csv(mapmatched_csv)
        rounds_data[r] = df

    return rounds_data


def plot_accuracy_comparison(rounds_data, out_path="results/mapmatch_gains.png"):
    rounds = sorted(list(rounds_data.keys()))
    if not rounds:
        print("No map-matched data found to plot.")
        return

    metrics = []

    for r in rounds:
        df = rounds_data[r]
        
        # SPP error
        if "uniform_horizontal_error_m" in df.columns:
            spp_err = df["uniform_horizontal_error_m"].dropna()
        elif "spp_lat" in df.columns and "truth_lat" in df.columns:
            from pyproj import Geod
            geod = Geod(ellps="WGS84")
            spp_err = df.apply(lambda row: geod.inv(row["spp_lon"], row["spp_lat"], row["truth_lon"], row["truth_lat"])[2], axis=1).dropna()
        else:
            spp_err = pd.Series(dtype=float)

        base_err = df["weighted_horizontal_error_m"].dropna() if "weighted_horizontal_error_m" in df.columns else pd.Series(dtype=float)
        mm_err = df["mapmatched_horizontal_error_m"].dropna()

        metrics.append({
            "round": f"Round {r}",
            "spp_rms": np.sqrt((spp_err**2).mean()) if len(spp_err) else np.nan,
            "spp_med": spp_err.median() if len(spp_err) else np.nan,
            "base_rms": np.sqrt((base_err**2).mean()) if len(base_err) else np.nan,
            "base_med": base_err.median() if len(base_err) else np.nan,
            "mm_rms": np.sqrt((mm_err**2).mean()),
            "mm_med": mm_err.median(),
        })

    mdf = pd.DataFrame(metrics)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    x = np.arange(len(rounds))
    width = 0.25

    # Plot 1: RMS Error
    ax1.bar(x - width, mdf["spp_rms"], width, label="SPP Raw", color=COLOURS["spp"])
    ax1.bar(x, mdf["base_rms"], width, label="Weighted Baseline", color=COLOURS["baseline"])
    bars_mm = ax1.bar(x + width, mdf["mm_rms"], width, label="HMM Map-Matched", color=COLOURS["mapmatched"])

    for bar in bars_mm:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.3f}m", ha='center', va='bottom', fontweight='bold', color='#1e8449')

    ax1.set_ylabel("Horizontal Error RMS (m)")
    ax1.set_title("Horizontal RMS Error Comparison", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mdf["round"])
    ax1.legend()
    ax1.set_ylim(0, max(mdf["spp_rms"].max(), mdf["base_rms"].max()) * 1.15)

    # Plot 2: Median Error
    ax2.bar(x - width, mdf["spp_med"], width, label="SPP Raw", color=COLOURS["spp"])
    ax2.bar(x, mdf["base_med"], width, label="Weighted Baseline", color=COLOURS["baseline"])
    bars_mm_med = ax2.bar(x + width, mdf["mm_med"], width, label="HMM Map-Matched", color=COLOURS["mapmatched"])

    for bar in bars_mm_med:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.3f}m", ha='center', va='bottom', fontweight='bold', color='#1e8449')

    ax2.set_ylabel("Median Horizontal Error (m)")
    ax2.set_title("Median Horizontal Error Comparison", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(mdf["round"])
    ax2.legend()
    ax2.set_ylim(0, max(mdf["spp_med"].max(), mdf["base_med"].max()) * 1.15)

    fig.suptitle("GNSS Map Matching Performance (Option B)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved summary chart to {out_path}")


def plot_trajectory_sample(rounds_data, out_path="results/mapmatch_trajectory_comparison.png"):
    rounds = sorted(list(rounds_data.keys()))
    if not rounds:
        return

    # 1. Individual plots for each round (Round 1, Round 2, Round 3)
    for r in rounds:
        df = rounds_data[r]
        
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.plot(df["truth_lon"], df["truth_lat"], 'k--', linewidth=2, label="NRTK Ground Truth", zorder=5)
        ax.plot(df["weighted_lon"], df["weighted_lat"], 'o-', color=COLOURS["baseline"], alpha=0.5, markersize=3, label="Weighted Baseline (Raw Jitter)", zorder=3)
        ax.plot(df["mapmatched_lon"], df["mapmatched_lat"], 's-', color=COLOURS["mapmatched"], linewidth=2, markersize=4, label="Map-Matched Trajectory", zorder=4)

        ax.set_xlabel("Longitude (deg)")
        ax.set_ylabel("Latitude (deg)")
        ax.set_title(f"Full Trajectory Map-Matching Comparison (Round {r} - {len(df)} Epochs)", fontweight="bold")
        ax.legend(framealpha=0.9)
        
        r_out_path = f"results/mapmatch_trajectory_comparison_round{r}.png"
        os.makedirs(os.path.dirname(r_out_path), exist_ok=True)
        fig.savefig(r_out_path, dpi=150)
        plt.close(fig)
        print(f"Saved Round {r} full trajectory plot to {r_out_path}")

    # 2. Combined multi-panel figure for all available rounds
    fig, axes = plt.subplots(1, len(rounds), figsize=(6 * len(rounds), 6))
    if len(rounds) == 1:
        axes = [axes]

    for idx, r in enumerate(rounds):
        ax = axes[idx]
        df = rounds_data[r]

        ax.plot(df["truth_lon"], df["truth_lat"], 'k--', linewidth=1.5, label="NRTK Ground Truth", zorder=5)
        ax.plot(df["weighted_lon"], df["weighted_lat"], 'o-', color=COLOURS["baseline"], alpha=0.5, markersize=2, label="Weighted Baseline", zorder=3)
        ax.plot(df["mapmatched_lon"], df["mapmatched_lat"], 's-', color=COLOURS["mapmatched"], linewidth=1.5, markersize=3, label="Map-Matched", zorder=4)

        ax.set_xlabel("Longitude (deg)")
        ax.set_ylabel("Latitude (deg)")
        ax.set_title(f"Round {r} ({len(df)} Epochs)", fontweight="bold")
        ax.legend(framealpha=0.9, fontsize=9)

    fig.suptitle("Full Trajectory Map-Matching Comparison Across NRTK Calibration Rounds", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved combined full trajectory plot to {out_path}")



def main():
    rounds_data = load_round_errors()
    if rounds_data:
        plot_accuracy_comparison(rounds_data)
        plot_trajectory_sample(rounds_data)


if __name__ == "__main__":
    main()

