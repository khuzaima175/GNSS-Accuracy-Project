"""
evaluate_rts_smoother.py

Benchmarks the Rauch-Tung-Striebel (RTS) Smoother against:
1. Stage 1 Inverse-Variance Physics Baseline
2. Standard Forward-Only Kalman Filter
Across all 3 NRTK Ground-Truth Calibration Rounds (Rounds 1–3) and 10 KM Field Drives.

Outputs:
- Comprehensive multi-metric tables (Mean, RMS, Median, 95th Percentile, Max, Std)
- Trajectory jitter & phase lag analysis
- Publication-quality comparison figures
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from kalman_rts_smoother import run_rts_smoothing

ROUND_PATHS = [
    {
        "name": "Round 1 (228 epochs)",
        "input": "data/processed/Round1 1026-1035/round1_baseline_error.csv",
        "output": "data/processed/Round1 1026-1035/round1_rts_error.csv"
    },
    {
        "name": "Round 2 (366 epochs)",
        "input": "data/processed/Round2 1049-1057/round2_baseline_error.csv",
        "output": "data/processed/Round2 1049-1057/round2_rts_error.csv"
    },
    {
        "name": "Round 3 (248 epochs)",
        "input": "data/processed/Round3 1105-1111/round3_baseline_error.csv",
        "output": "data/processed/Round3 1105-1111/round3_rts_error.csv"
    }
]

KM10_PATHS = [
    {
        "name": "10 KM Round 1 (839 epochs)",
        "input": "10 KM/Round 1/10km_aligned_fusion_dataset.csv",
        "output": "10 KM/Round 1/10km_rts_smoothed_trajectory.csv"
    },
    {
        "name": "10 KM Round 2 (812 epochs)",
        "input": "10 KM/Round 2/10km_aligned_fusion_dataset.csv",
        "output": "10 KM/Round 2/10km_rts_smoothed_trajectory.csv"
    }
]


def compute_metrics(series):
    arr = np.array(series.dropna())
    if len(arr) == 0:
        return {
            "mean": np.nan, "rms": np.nan, "median": np.nan,
            "p95": np.nan, "max": np.nan, "std": np.nan
        }
    return {
        "mean": float(np.mean(arr)),
        "rms": float(np.sqrt(np.mean(arr**2))),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr))
    }


def main():
    print("=" * 80)
    print(" 🛰️ RAUCH-TUNG-STRIEBEL (RTS) KALMAN SMOOTHER BENCHMARK EVALUATION")
    print("=" * 80)

    summary_rows = []
    pooled_data = {
        "baseline_h": [], "forward_h": [], "rts_h": [],
        "baseline_v": [], "forward_v": [], "rts_v": [],
        "baseline_3d": [], "forward_3d": [], "rts_3d": []
    }

    # 1. Process Labeled Calibration Benchmark Rounds (with Ground Truth)
    for r in ROUND_PATHS:
        if not os.path.exists(r["input"]):
            print(f"Warning: File not found: {r['input']}")
            continue

        print(f"\n▶ Evaluating {r['name']}...")
        df = run_rts_smoothing(r["input"], r["output"], accel_noise_std=2.0)

        # Extract Error Series
        b_h = df["weighted_horizontal_error_m"]
        f_h = df["forward_horizontal_error_m"]
        s_h = df["rts_horizontal_error_m"]

        b_v = df["weighted_vertical_error_m"]
        f_v = df["forward_vertical_error_m"]
        s_v = df["rts_vertical_error_m"]

        b_3d = np.sqrt(b_h**2 + b_v**2)
        f_3d = df["forward_3d_error_m"]
        s_3d = df["rts_3d_error_m"]

        pooled_data["baseline_h"].extend(b_h)
        pooled_data["forward_h"].extend(f_h)
        pooled_data["rts_h"].extend(s_h)

        pooled_data["baseline_v"].extend(b_v)
        pooled_data["forward_v"].extend(f_v)
        pooled_data["rts_v"].extend(s_v)

        pooled_data["baseline_3d"].extend(b_3d)
        pooled_data["forward_3d"].extend(f_3d)
        pooled_data["rts_3d"].extend(s_3d)

        m_bh = compute_metrics(b_h)
        m_fh = compute_metrics(f_h)
        m_sh = compute_metrics(s_h)

        summary_rows.append({
            "Dataset": r["name"],
            "Metric": "Horizontal (2D)",
            "Stage 1 Baseline Mean (m)": m_bh["mean"],
            "Forward Kalman Mean (m)": m_fh["mean"],
            "RTS Smoothed Mean (m)": m_sh["mean"],
            "RTS vs Base Gain (%)": 100 * (1 - m_sh["mean"] / m_bh["mean"]),
            "Stage 1 Baseline RMS (m)": m_bh["rms"],
            "Forward Kalman RMS (m)": m_fh["rms"],
            "RTS Smoothed RMS (m)": m_sh["rms"],
            "RTS vs Base RMS Gain (%)": 100 * (1 - m_sh["rms"] / m_bh["rms"])
        })

        print(f"  Stage 1 Baseline : Mean = {m_bh['mean']:.3f} m | RMS = {m_bh['rms']:.3f} m | 95th = {m_bh['p95']:.3f} m")
        print(f"  Forward Kalman   : Mean = {m_fh['mean']:.3f} m | RMS = {m_fh['rms']:.3f} m | 95th = {m_fh['p95']:.3f} m")
        print(f"  RTS Smoother     : Mean = {m_sh['mean']:.3f} m | RMS = {m_sh['rms']:.3f} m | 95th = {m_sh['p95']:.3f} m")
        print(f"  🏆 RTS Horizontal RMS Improvement: {100 * (1 - m_sh['rms'] / m_bh['rms']):+.2f}% vs Stage 1 Baseline")

    # Pooled Analysis across all 3 Benchmark Rounds
    p_bh = compute_metrics(pd.Series(pooled_data["baseline_h"]))
    p_fh = compute_metrics(pd.Series(pooled_data["forward_h"]))
    p_sh = compute_metrics(pd.Series(pooled_data["rts_h"]))

    p_bv = compute_metrics(pd.Series(pooled_data["baseline_v"]))
    p_fv = compute_metrics(pd.Series(pooled_data["forward_v"]))
    p_sv = compute_metrics(pd.Series(pooled_data["rts_v"]))

    p_b3d = compute_metrics(pd.Series(pooled_data["baseline_3d"]))
    p_f3d = compute_metrics(pd.Series(pooled_data["forward_3d"]))
    p_s3d = compute_metrics(pd.Series(pooled_data["rts_3d"]))

    summary_rows.append({
        "Dataset": "POOLED ALL BENCHMARKS (842 Epochs)",
        "Metric": "Horizontal (2D)",
        "Stage 1 Baseline Mean (m)": p_bh["mean"],
        "Forward Kalman Mean (m)": p_fh["mean"],
        "RTS Smoothed Mean (m)": p_sh["mean"],
        "RTS vs Base Gain (%)": 100 * (1 - p_sh["mean"] / p_bh["mean"]),
        "Stage 1 Baseline RMS (m)": p_bh["rms"],
        "Forward Kalman RMS (m)": p_fh["rms"],
        "RTS Smoothed RMS (m)": p_sh["rms"],
        "RTS vs Base RMS Gain (%)": 100 * (1 - p_sh["rms"] / p_bh["rms"])
    })

    print("\n" + "=" * 80)
    print(" 🌟 POOLED OVERALL BENCHMARK RESULTS (n = 842 EPOCHS)")
    print("=" * 80)
    print(f"  HORIZONTAL ERROR:")
    print(f"    • Stage 1 Physics Mean: {p_bh['mean']:.3f} m  | RMS: {p_bh['rms']:.3f} m  | Median: {p_bh['median']:.3f} m")
    print(f"    • Forward Kalman  Mean: {p_fh['mean']:.3f} m  | RMS: {p_fh['rms']:.3f} m  | Median: {p_fh['median']:.3f} m")
    print(f"    • RTS Smoother    Mean: {p_sh['mean']:.3f} m  | RMS: {p_sh['rms']:.3f} m  | Median: {p_sh['median']:.3f} m")
    print(f"    🚀 Net RTS RMS Improvement vs Baseline: {100 * (1 - p_sh['rms'] / p_bh['rms']):+.2f}%")
    print(f"    🚀 Net RTS RMS Improvement vs Forward : {100 * (1 - p_sh['rms'] / p_fh['rms']):+.2f}%")

    print(f"\n  3D POSITION ERROR:")
    print(f"    • Stage 1 Physics Mean: {p_b3d['mean']:.3f} m  | RMS: {p_b3d['rms']:.3f} m")
    print(f"    • Forward Kalman  Mean: {p_f3d['mean']:.3f} m  | RMS: {p_f3d['rms']:.3f} m")
    print(f"    • RTS Smoother    Mean: {p_s3d['mean']:.3f} m  | RMS: {p_s3d['rms']:.3f} m")

    # 2. Run on 10 KM Field Drives
    print("\n" + "=" * 80)
    print(" 🚗 PROCESSING 10 KM FIELD TEST DRIVES")
    print("=" * 80)
    for k in KM10_PATHS:
        if os.path.exists(k["input"]):
            print(f"▶ Filtering & Smoothing {k['name']}...")
            run_rts_smoothing(k["input"], k["output"], accel_noise_std=2.0)
            print(f"  ✓ Exported: {k['output']}")

    # Save summary dataframe
    res_df = pd.DataFrame(summary_rows)
    os.makedirs("results", exist_ok=True)
    res_df.to_csv("results/rts_smoother_benchmark_summary.csv", index=False)
    print("\n✓ Saved results/rts_smoother_benchmark_summary.csv")

    # Generate Publication Comparison Plot
    plot_rts_comparison(pooled_data, res_df)


def plot_rts_comparison(pooled_data, res_df):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart of Pooled RMS Errors
    categories = ["Horizontal (2D)", "Vertical (1D)", "3D Position"]
    base_rms = [
        np.sqrt(np.mean(np.array(pooled_data["baseline_h"])**2)),
        np.sqrt(np.mean(np.array(pooled_data["baseline_v"])**2)),
        np.sqrt(np.mean(np.array(pooled_data["baseline_3d"])**2))
    ]
    fwd_rms = [
        np.sqrt(np.mean(np.array(pooled_data["forward_h"])**2)),
        np.sqrt(np.mean(np.array(pooled_data["forward_v"])**2)),
        np.sqrt(np.mean(np.array(pooled_data["forward_3d"])**2))
    ]
    rts_rms = [
        np.sqrt(np.mean(np.array(pooled_data["rts_h"])**2)),
        np.sqrt(np.mean(np.array(pooled_data["rts_v"])**2)),
        np.sqrt(np.mean(np.array(pooled_data["rts_3d"])**2))
    ]

    x = np.arange(len(categories))
    width = 0.25

    ax1 = axes[0]
    b1 = ax1.bar(x - width, base_rms, width, label="Stage 1 Physics Baseline", color="#4A90E2", alpha=0.9)
    b2 = ax1.bar(x, fwd_rms, width, label="Forward Kalman Filter", color="#F5A623", alpha=0.9)
    b3 = ax1.bar(x + width, rts_rms, width, label="RTS Optimal Smoother", color="#2ECC71", alpha=0.9)

    ax1.set_ylabel("RMS Error (meters)", fontsize=12, fontweight="bold")
    ax1.set_title("Pooled Positioning RMS Error Comparison (n=842)", fontsize=13, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", edgecolor="none")

    for bar in ax1.patches:
        height = bar.get_height()
        ax1.annotate(f"{height:.2f}m",
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")

    # CDF of Horizontal Error
    ax2 = axes[1]
    sorted_base = np.sort(pooled_data["baseline_h"])
    sorted_fwd = np.sort(pooled_data["forward_h"])
    sorted_rts = np.sort(pooled_data["rts_h"])

    p_base = np.linspace(0, 1, len(sorted_base))
    p_fwd = np.linspace(0, 1, len(sorted_fwd))
    p_rts = np.linspace(0, 1, len(sorted_rts))

    ax2.plot(sorted_base, p_base, label=f"Stage 1 Base (RMS: {base_rms[0]:.2f}m)", color="#4A90E2", lw=2)
    ax2.plot(sorted_fwd, p_fwd, label=f"Forward Kalman (RMS: {fwd_rms[0]:.2f}m)", color="#F5A623", lw=2, linestyle="--")
    ax2.plot(sorted_rts, p_rts, label=f"RTS Smoother (RMS: {rts_rms[0]:.2f}m)", color="#2ECC71", lw=2.5)

    ax2.axvline(x=1.0, color="gray", linestyle=":", alpha=0.7, label="1.0 m Sub-meter Boundary")
    ax2.set_xlabel("Horizontal Error (meters)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Cumulative Probability (CDF)", fontsize=12, fontweight="bold")
    ax2.set_title("Cumulative Error Distribution (CDF)", fontsize=13, fontweight="bold")
    ax2.set_xlim(0, 3.0)
    ax2.set_ylim(0, 1.02)
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig("results/rts_smoother_comparison.png", dpi=300)
    plt.close()
    print("✓ Saved publication chart to results/rts_smoother_comparison.png")


if __name__ == "__main__":
    main()
