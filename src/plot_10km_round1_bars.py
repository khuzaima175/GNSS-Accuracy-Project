"""
plot_10km_round1_bars.py

Generates publication-quality, error-free grouped bar graphs for 10 KM Round 1
comparing Horizontal, Vertical, and 3D RMS values across streams and model stages.

Outputs:
  - 10 KM/Round 1/10km_round1_rms_bar_chart.png
  - data/processed/10KM_Round1/10km_round1_rms_bar_chart.png
  - results/10km_round1_rms_bar_chart.png
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_bar_chart():
    r1_dir = Path("10 KM/Round 1")
    out_proc_dir = Path("data/processed/10KM_Round1")
    results_dir = Path("results")
    
    out_proc_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = r1_dir / "10km_round1_evaluation_summary.csv"
    if not summary_path.exists():
        print(f"[ERROR] Summary file not found at {summary_path}")
        sys.exit(1)

    df = pd.read_csv(summary_path)

    # Convert comparison label to dictionary for fast lookup
    summary_map = df.set_index("Comparison").to_dict(orient="index")

    # Set up matplotlib style parameters
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 1.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)

    colors = {
        "Horizontal": "#1f77b4",  # Muted Blue
        "Vertical": "#2ca02c",    # Muted Green
        "3D": "#d62728"           # Muted Red
    }

    # -------------------------------------------------------------------------
    # Panel 1: RMS Displacements relative to SPP Raw Reference
    # -------------------------------------------------------------------------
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

    ax1.set_title("10 KM Round 1 — RMS Displacements vs SPP Reference", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("RMS Displacement (meters)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels1, fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 13.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=9)

    # Value annotations for Panel 1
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

    # -------------------------------------------------------------------------
    # Panel 2: Precision Consistency & Model Residual Shifts
    # -------------------------------------------------------------------------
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
    ax2.set_ylim(0, 6.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=9)

    annotate_bars(ax2, rects4)
    annotate_bars(ax2, rects5)
    annotate_bars(ax2, rects6)

    plt.tight_layout()

    # Save to all target folders
    out_files = [
        r1_dir / "10km_round1_rms_bar_chart.png",
        out_proc_dir / "10km_round1_rms_bar_chart.png",
        results_dir / "10km_round1_rms_bar_chart.png"
    ]

    for out_file in out_files:
        fig.savefig(out_file, dpi=300, bbox_inches="tight")
        print(f"Saved bar chart -> {out_file}")

    plt.close(fig)


if __name__ == "__main__":
    generate_bar_chart()
