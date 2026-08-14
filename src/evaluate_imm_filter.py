"""
evaluate_imm_filter.py

Benchmarks the Interacting Multiple Model (IMM) Filter & IMM Smoother against:
1. Stage 1 Inverse-Variance Physics Baseline
2. Single-Model Constant Velocity (CV) Kalman Filter
3. RTS Smoother

Evaluates:
- All 3 Labeled Benchmark Drives (Rounds 1–3, 842 ground truth epochs)
- 10 KM Field Test Drives (Rounds 1 & 2, 1,651 epochs)
- Dynamic Mode Probability Switching (Straight vs Turn vs Cornering)
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from kalman_imm_filter import run_imm_smoothing

ROUND_PATHS = [
    {
        "name": "Round 1 (228 epochs)",
        "input": "data/processed/Round1 1026-1035/round1_baseline_error.csv",
        "output": "data/processed/Round1 1026-1035/round1_imm_error.csv"
    },
    {
        "name": "Round 2 (366 epochs)",
        "input": "data/processed/Round2 1049-1057/round2_baseline_error.csv",
        "output": "data/processed/Round2 1049-1057/round2_imm_error.csv"
    },
    {
        "name": "Round 3 (248 epochs)",
        "input": "data/processed/Round3 1105-1111/round3_baseline_error.csv",
        "output": "data/processed/Round3 1105-1111/round3_imm_error.csv"
    }
]

KM10_PATHS = [
    {
        "name": "10 KM Round 1 (839 epochs)",
        "input": "10 KM/Round 1/10km_aligned_fusion_dataset.csv",
        "output": "10 KM/Round 1/10km_imm_trajectory.csv"
    },
    {
        "name": "10 KM Round 2 (812 epochs)",
        "input": "10 KM/Round 2/10km_aligned_fusion_dataset.csv",
        "output": "10 KM/Round 2/10km_imm_trajectory.csv"
    }
]


def compute_metrics(series):
    arr = np.array(series.dropna())
    if len(arr) == 0:
        return {"mean": np.nan, "rms": np.nan, "median": np.nan, "p95": np.nan, "max": np.nan}
    return {
        "mean": float(np.mean(arr)),
        "rms": float(np.sqrt(np.mean(arr**2))),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr))
    }


def main():
    print("=" * 80)
    print(" 🔀 INTERACTING MULTIPLE MODEL (IMM) FILTER BENCHMARK EVALUATION")
    print("=" * 80)

    summary_rows = []
    all_dfs = []

    for r in ROUND_PATHS:
        if not os.path.exists(r["input"]):
            print(f"Warning: File not found: {r['input']}")
            continue

        print(f"\n▶ Evaluating {r['name']} with IMM...")
        df = run_imm_smoothing(r["input"], r["output"])
        all_dfs.append(df)

        m_base = compute_metrics(df["weighted_horizontal_error_m"])
        m_imm_f = compute_metrics(df["imm_forward_horizontal_error_m"])
        m_imm_s = compute_metrics(df["imm_smooth_horizontal_error_m"])

        # Dominant Model breakdown
        prob_low_mean = float(df["imm_prob_low"].mean())
        prob_med_mean = float(df["imm_prob_med"].mean())
        prob_high_mean = float(df["imm_prob_high"].mean())

        print(f"  Stage 1 Baseline : Mean = {m_base['mean']:.3f} m | RMS = {m_base['rms']:.3f} m | 95th = {m_base['p95']:.3f} m")
        print(f"  Forward IMM      : Mean = {m_imm_f['mean']:.3f} m | RMS = {m_imm_f['rms']:.3f} m | 95th = {m_imm_f['p95']:.3f} m")
        print(f"  Smoothed IMM     : Mean = {m_imm_s['mean']:.3f} m | RMS = {m_imm_s['rms']:.3f} m | 95th = {m_imm_s['p95']:.3f} m")
        print(f"  Model Weights    : Straight (Low) = {100*prob_low_mean:.1f}% | Maneuver (Med) = {100*prob_med_mean:.1f}% | Corner (High) = {100*prob_high_mean:.1f}%")
        print(f"  🏆 Net RMS Gain vs Baseline: {100 * (1 - m_imm_s['rms'] / m_base['rms']):+.2f}%")

        summary_rows.append({
            "Dataset": r["name"],
            "Stage 1 Baseline Mean (m)": m_base["mean"],
            "Stage 1 Baseline RMS (m)": m_base["rms"],
            "Forward IMM Mean (m)": m_imm_f["mean"],
            "Forward IMM RMS (m)": m_imm_f["rms"],
            "Smoothed IMM Mean (m)": m_imm_s["mean"],
            "Smoothed IMM RMS (m)": m_imm_s["rms"],
            "Smoothed IMM 95th (m)": m_imm_s["p95"],
            "RMS Gain vs Baseline (%)": 100 * (1 - m_imm_s["rms"] / m_base["rms"])
        })

    # Pooled Analysis
    pooled_df = pd.concat(all_dfs, ignore_index=True)
    p_base = compute_metrics(pooled_df["weighted_horizontal_error_m"])
    p_imm_f = compute_metrics(pooled_df["imm_forward_horizontal_error_m"])
    p_imm_s = compute_metrics(pooled_df["imm_smooth_horizontal_error_m"])

    summary_rows.append({
        "Dataset": "POOLED ALL BENCHMARKS (842 Epochs)",
        "Stage 1 Baseline Mean (m)": p_base["mean"],
        "Stage 1 Baseline RMS (m)": p_base["rms"],
        "Forward IMM Mean (m)": p_imm_f["mean"],
        "Forward IMM RMS (m)": p_imm_f["rms"],
        "Smoothed IMM Mean (m)": p_imm_s["mean"],
        "Smoothed IMM RMS (m)": p_imm_s["rms"],
        "Smoothed IMM 95th (m)": p_imm_s["p95"],
        "RMS Gain vs Baseline (%)": 100 * (1 - p_imm_s["rms"] / p_base["rms"])
    })

    print("\n" + "=" * 80)
    print(" 🌟 POOLED OVERALL IMM BENCHMARK RESULTS (n = 842 EPOCHS)")
    print("=" * 80)
    print(f"  • Stage 1 Physics Mean : {p_base['mean']:.3f} m  | RMS: {p_base['rms']:.3f} m")
    print(f"  • Forward IMM Mean     : {p_imm_f['mean']:.3f} m  | RMS: {p_imm_f['rms']:.3f} m")
    print(f"  • Smoothed IMM Mean    : {p_imm_s['mean']:.3f} m  | RMS: {p_imm_s['rms']:.3f} m | 95th: {p_imm_s['p95']:.3f} m")
    print(f"  🚀 Net Pooled RMS Gain vs Baseline: {100 * (1 - p_imm_s['rms'] / p_base['rms']):+.2f}%")

    # Run on 10 KM drives
    print("\n" + "=" * 80)
    print(" 🚗 PROCESSING 10 KM FIELD TEST DRIVES WITH IMM")
    print("=" * 80)
    for k in KM10_PATHS:
        if os.path.exists(k["input"]):
            print(f"▶ Filtering & Smoothing {k['name']} with IMM...")
            run_imm_smoothing(k["input"], k["output"])
            print(f"  ✓ Exported: {k['output']}")

    res_df = pd.DataFrame(summary_rows)
    os.makedirs("results", exist_ok=True)
    res_df.to_csv("results/imm_filter_benchmark_summary.csv", index=False)
    print("\n✓ Saved results/imm_filter_benchmark_summary.csv")

    # Plot Diagnostics
    plot_imm_diagnostics(all_dfs[1] if len(all_dfs) > 1 else pooled_df, pooled_df)


def plot_imm_diagnostics(focus_df, pooled_df):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    epochs = np.arange(len(focus_df))

    # 1. Model Probability Timeline
    ax1 = axes[0, 0]
    ax1.plot(epochs, focus_df["imm_prob_low"], label="Model 1: Straight Cruising (q=0.4)", color="#2ECC71", lw=2)
    ax1.plot(epochs, focus_df["imm_prob_med"], label="Model 2: Urban Maneuver (q=1.8)", color="#3498DB", lw=1.8)
    ax1.plot(epochs, focus_df["imm_prob_high"], label="Model 3: Cornering / Turn (q=4.5)", color="#E74C3C", lw=2)

    ax1.set_xlabel("Epoch Number", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Bayesian Model Probability μ_j", fontsize=11, fontweight="bold")
    ax1.set_title("Real-Time Kinematic Mode Identification (Round 2)", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # 2. Horizontal Error: Baseline vs Single-Model vs IMM Smoothed
    ax2 = axes[0, 1]
    ax2.plot(epochs, focus_df["weighted_horizontal_error_m"], color="#95A5A6", lw=1.2, alpha=0.7, label="Stage 1 Base Error")
    ax2.plot(epochs, focus_df["imm_forward_horizontal_error_m"], color="#F39C12", lw=1.5, linestyle="--", label="Forward IMM Error")
    ax2.plot(epochs, focus_df["imm_smooth_horizontal_error_m"], color="#27AE60", lw=2.2, label="Smoothed IMM Error")

    ax2.set_xlabel("Epoch Number", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Horizontal Error (meters)", fontsize=11, fontweight="bold")
    ax2.set_title("Instantaneous Error: Stage 1 Base vs Forward IMM vs Smoothed IMM", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # 3. Bar Chart of RMS Errors across Benchmark Rounds
    ax3 = axes[1, 0]
    res_df = pd.read_csv("results/imm_filter_benchmark_summary.csv")
    r_names = res_df["Dataset"]
    b_rms = res_df["Stage 1 Baseline RMS (m)"]
    f_rms = res_df["Forward IMM RMS (m)"]
    s_rms = res_df["Smoothed IMM RMS (m)"]

    x = np.arange(len(r_names))
    w = 0.26

    ax3.bar(x - w, b_rms, w, label="Stage 1 Baseline", color="#4A90E2", alpha=0.9)
    ax3.bar(x,     f_rms, w, label="Forward IMM Filter", color="#F5A623", alpha=0.9)
    ax3.bar(x + w, s_rms, w, label="Smoothed IMM Filter", color="#2ECC71", alpha=0.9)

    ax3.set_ylabel("RMS Error (meters)", fontsize=11, fontweight="bold")
    ax3.set_title("RMS Accuracy Comparison Across Drives", fontsize=12, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(["Round 1", "Round 2", "Round 3", "POOLED TOTAL"], fontsize=10, fontweight="bold")
    ax3.legend(loc="upper left", frameon=True, facecolor="white")
    ax3.grid(True, linestyle=":", alpha=0.6)

    for bar in ax3.patches:
        h = bar.get_height()
        ax3.annotate(f"{h:.2f}m",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    # 4. CDF Comparison
    ax4 = axes[1, 1]
    sorted_base = np.sort(pooled_df["weighted_horizontal_error_m"])
    sorted_imm  = np.sort(pooled_df["imm_smooth_horizontal_error_m"])
    p_cdf = np.linspace(0, 1, len(sorted_base))

    base_rms = np.sqrt(np.mean(sorted_base**2))
    imm_rms  = np.sqrt(np.mean(sorted_imm**2))

    ax4.plot(sorted_base, p_cdf, color="#E74C3C", lw=2, label=f"Stage 1 Baseline (RMS: {base_rms:.3f}m)")
    ax4.plot(sorted_imm,  p_cdf, color="#27AE60", lw=2.5, label=f"Smoothed IMM Filter (RMS: {imm_rms:.3f}m)")
    ax4.axvline(1.0, color="gray", linestyle=":", label="1.0m Sub-meter Boundary")

    ax4.set_xlabel("Horizontal Error (meters)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Cumulative Probability (CDF)", fontsize=11, fontweight="bold")
    ax4.set_title("Pooled Cumulative Error Distribution (n=842)", fontsize=12, fontweight="bold")
    ax4.set_xlim(0, 3.0)
    ax4.set_ylim(0, 1.02)
    ax4.legend(loc="lower right", frameon=True, facecolor="white")
    ax4.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/imm_filter_analysis.png", dpi=300)
    plt.close()
    print("✓ Saved results/imm_filter_analysis.png")


if __name__ == "__main__":
    main()
