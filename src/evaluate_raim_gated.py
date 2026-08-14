"""
evaluate_raim_gated.py

Evaluates the Chi-Square RAIM/FDE Gated Kalman Filter & RTS Smoother.
Compares:
1. Stage 1 Baseline
2. Standard RTS Smoother
3. RAIM/FDE Gated RTS Smoother (with Outlier Rejection & Adaptive Covariance)

Generates:
- Statistical summary table (CSV)
- NIS (Normalized Innovation Squared) distribution and anomaly rejection diagnostics
- Trajectory and error reduction figures
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from kalman_raim_gated import run_raim_gated_smoothing, CHI2_3_95, CHI2_3_99, CHI2_3_999

ROUND_PATHS = [
    {
        "name": "Round 1 (228 epochs)",
        "input": "data/processed/Round1 1026-1035/round1_baseline_error.csv",
        "output": "data/processed/Round1 1026-1035/round1_raim_error.csv"
    },
    {
        "name": "Round 2 (366 epochs)",
        "input": "data/processed/Round2 1049-1057/round2_baseline_error.csv",
        "output": "data/processed/Round2 1049-1057/round2_raim_error.csv"
    },
    {
        "name": "Round 3 (248 epochs)",
        "input": "data/processed/Round3 1105-1111/round3_baseline_error.csv",
        "output": "data/processed/Round3 1105-1111/round3_raim_error.csv"
    }
]

KM10_PATHS = [
    {
        "name": "10 KM Round 1 (839 epochs)",
        "input": "10 KM/Round 1/10km_aligned_fusion_dataset.csv",
        "output": "10 KM/Round 1/10km_raim_gated_trajectory.csv"
    },
    {
        "name": "10 KM Round 2 (812 epochs)",
        "input": "10 KM/Round 2/10km_aligned_fusion_dataset.csv",
        "output": "10 KM/Round 2/10km_raim_gated_trajectory.csv"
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
    print(" 🛡️ CHI-SQUARE (χ²) RAIM / FDE ANOMALY GATING BENCHMARK EVALUATION")
    print("=" * 80)

    summary_rows = []
    all_dfs = []

    for r in ROUND_PATHS:
        if not os.path.exists(r["input"]):
            print(f"Warning: File not found: {r['input']}")
            continue

        print(f"\n▶ Evaluating {r['name']}...")
        df = run_raim_gated_smoothing(r["input"], r["output"], accel_noise_std=2.0)
        all_dfs.append(df)

        m_base = compute_metrics(df["weighted_horizontal_error_m"])
        m_rts = compute_metrics(df["raim_rts_horizontal_error_m"])

        nominal_cnt = int(np.sum(df["raim_gate_status"] == 0))
        soft_cnt = int(np.sum(df["raim_gate_status"] == 1))
        hard_cnt = int(np.sum(df["raim_gate_status"] == 2))

        print(f"  Stage 1 Baseline : Mean = {m_base['mean']:.3f} m | RMS = {m_base['rms']:.3f} m | 95th = {m_base['p95']:.3f} m")
        print(f"  RAIM-Gated RTS   : Mean = {m_rts['mean']:.3f} m | RMS = {m_rts['rms']:.3f} m | 95th = {m_rts['p95']:.3f} m")
        print(f"  Integrity Status : Nominal = {nominal_cnt} ({100*nominal_cnt/len(df):.1f}%) | "
              f"Soft Gated = {soft_cnt} ({100*soft_cnt/len(df):.1f}%) | "
              f"Hard Excluded = {hard_cnt} ({100*hard_cnt/len(df):.1f}%)")
        print(f"  🏆 Net RMS Gain vs Baseline: {100 * (1 - m_rts['rms'] / m_base['rms']):+.2f}%")

        summary_rows.append({
            "Dataset": r["name"],
            "Total Epochs": len(df),
            "Nominal Epochs": nominal_cnt,
            "Soft Gated Epochs": soft_cnt,
            "Hard Excluded Epochs": hard_cnt,
            "Baseline Mean (m)": m_base["mean"],
            "Baseline RMS (m)": m_base["rms"],
            "Baseline 95th (m)": m_base["p95"],
            "RAIM RTS Mean (m)": m_rts["mean"],
            "RAIM RTS RMS (m)": m_rts["rms"],
            "RAIM RTS 95th (m)": m_rts["p95"],
            "RMS Improvement (%)": 100 * (1 - m_rts["rms"] / m_base["rms"])
        })

    # Pooled Analysis
    pooled_df = pd.concat(all_dfs, ignore_index=True)
    p_base = compute_metrics(pooled_df["weighted_horizontal_error_m"])
    p_rts = compute_metrics(pooled_df["raim_rts_horizontal_error_m"])

    total_n = len(pooled_df)
    tot_nom = int(np.sum(pooled_df["raim_gate_status"] == 0))
    tot_soft = int(np.sum(pooled_df["raim_gate_status"] == 1))
    tot_hard = int(np.sum(pooled_df["raim_gate_status"] == 2))

    summary_rows.append({
        "Dataset": "POOLED ALL BENCHMARKS (842 Epochs)",
        "Total Epochs": total_n,
        "Nominal Epochs": tot_nom,
        "Soft Gated Epochs": tot_soft,
        "Hard Excluded Epochs": tot_hard,
        "Baseline Mean (m)": p_base["mean"],
        "Baseline RMS (m)": p_base["rms"],
        "Baseline 95th (m)": p_base["p95"],
        "RAIM RTS Mean (m)": p_rts["mean"],
        "RAIM RTS RMS (m)": p_rts["rms"],
        "RAIM RTS 95th (m)": p_rts["p95"],
        "RMS Improvement (%)": 100 * (1 - p_rts["rms"] / p_base["rms"])
    })

    print("\n" + "=" * 80)
    print(" 🌟 POOLED INTEGRITY & ANOMALY RESULTS (n = 842 EPOCHS)")
    print("=" * 80)
    print(f"  • Nominal Clean Signals : {tot_nom} / {total_n} ({100*tot_nom/total_n:.1f}%)")
    print(f"  • Soft Downweighted     : {tot_soft} / {total_n} ({100*tot_soft/total_n:.1f}%)")
    print(f"  • Hard Excluded Spikes  : {tot_hard} / {total_n} ({100*tot_hard/total_n:.1f}%)")
    print(f"  • Baseline Horizontal Mean : {p_base['mean']:.3f} m | RMS: {p_base['rms']:.3f} m | 95th: {p_base['p95']:.3f} m")
    print(f"  • RAIM RTS Horizontal Mean : {p_rts['mean']:.3f} m | RMS: {p_rts['rms']:.3f} m | 95th: {p_rts['p95']:.3f} m")
    print(f"  🚀 Net Pooled RMS Gain: {100 * (1 - p_rts['rms'] / p_base['rms']):+.2f}%")

    # Run on 10 KM drives
    print("\n" + "=" * 80)
    print(" 🚗 PROCESSING 10 KM FIELD TEST DRIVES WITH RAIM/FDE GATING")
    print("=" * 80)
    for k in KM10_PATHS:
        if os.path.exists(k["input"]):
            print(f"▶ Gating & Smoothing {k['name']}...")
            df_km = run_raim_gated_smoothing(k["input"], k["output"], accel_noise_std=2.0)
            nom = int(np.sum(df_km["raim_gate_status"] == 0))
            sft = int(np.sum(df_km["raim_gate_status"] == 1))
            hrd = int(np.sum(df_km["raim_gate_status"] == 2))
            print(f"  ✓ Exported: {k['output']} | Anomalies Filtered: {sft + hrd} ({hrd} severe rejections)")

    # Save summary table
    res_df = pd.DataFrame(summary_rows)
    os.makedirs("results", exist_ok=True)
    res_df.to_csv("results/raim_gated_benchmark_summary.csv", index=False)
    print("\n✓ Saved results/raim_gated_benchmark_summary.csv")

    # Plot Diagnostics
    plot_raim_diagnostics(all_dfs[1] if len(all_dfs) > 1 else pooled_df, pooled_df)


def plot_raim_diagnostics(focus_df, pooled_df):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. NIS Timeline & Chi-Square Thresholds (Focus Drive: Round 2)
    ax1 = axes[0, 0]
    epochs = np.arange(len(focus_df))
    nis = focus_df["raim_nis"]
    status = focus_df["raim_gate_status"]

    ax1.plot(epochs, nis, color="#2C3E50", lw=1.5, label="NIS Mahalanobis Metric (γ_k)", zorder=2)
    ax1.axhline(CHI2_3_95, color="#F39C12", linestyle="--", lw=1.8, label="χ²(3, 0.95) = 7.82 (Soft Gate)")
    ax1.axhline(CHI2_3_999, color="#E74C3C", linestyle="-.", lw=1.8, label="χ²(3, 0.999) = 16.27 (Hard Reject)")

    # Highlight Soft and Hard exclusions
    soft_idx = epochs[status == 1]
    hard_idx = epochs[status == 2]
    if len(soft_idx) > 0:
        ax1.scatter(soft_idx, nis[soft_idx], color="#F39C12", s=40, zorder=3, label=f"Soft Gated (n={len(soft_idx)})")
    if len(hard_idx) > 0:
        ax1.scatter(hard_idx, nis[hard_idx], color="#E74C3C", s=60, marker="x", lw=2, zorder=4, label=f"Hard Excluded (n={len(hard_idx)})")

    ax1.set_xlabel("Epoch Number", fontsize=11, fontweight="bold")
    ax1.set_ylabel("NIS Value (γ_k)", fontsize=11, fontweight="bold")
    ax1.set_title("Real-Time Innovation Anomaly Detection (NIS vs χ² Thresholds)", fontsize=12, fontweight="bold")
    ax1.set_yscale("log")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # 2. Histogram of NIS vs Theoretical Chi-Square(3)
    ax2 = axes[0, 1]
    from scipy.stats import chi2
    clean_nis = pooled_df["raim_nis"][pooled_df["raim_nis"] > 0]
    ax2.hist(clean_nis, bins=50, density=True, range=(0, 25), color="#3498DB", alpha=0.7, label="Observed NIS Distribution")

    x_chi = np.linspace(0, 25, 200)
    y_chi = chi2.pdf(x_chi, df=3)
    ax2.plot(x_chi, y_chi, color="#E74C3C", lw=2.5, label="Theoretical χ²(df=3) PDF")
    ax2.axvline(CHI2_3_95, color="#F39C12", linestyle="--", lw=1.5, label="95% Threshold")

    ax2.set_xlabel("Normalized Innovation Squared (γ_k)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax2.set_title("Pooled NIS vs Theoretical χ²(3) Distribution", fontsize=12, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")
    ax2.grid(True, linestyle=":", alpha=0.6)

    # 3. Horizontal Error: Baseline vs Standard RTS vs RAIM RTS
    ax3 = axes[1, 0]
    ax3.plot(epochs, focus_df["weighted_horizontal_error_m"], color="#95A5A6", lw=1.2, alpha=0.7, label="Stage 1 Base Error")
    ax3.plot(epochs, focus_df["raim_forward_horizontal_error_m"], color="#F39C12", lw=1.5, linestyle="--", label="RAIM Forward Kalman")
    ax3.plot(epochs, focus_df["raim_rts_horizontal_error_m"], color="#27AE60", lw=2.0, label="RAIM Gated RTS Smoother")

    ax3.set_xlabel("Epoch Number", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Horizontal Error (meters)", fontsize=11, fontweight="bold")
    ax3.set_title("Horizontal Error Suppression with RAIM Gating", fontsize=12, fontweight="bold")
    ax3.legend(loc="upper right", frameon=True, facecolor="white")
    ax3.grid(True, linestyle=":", alpha=0.6)

    # 4. Error CDF Comparison (Pooled 842 Epochs)
    ax4 = axes[1, 1]
    sorted_base = np.sort(pooled_df["weighted_horizontal_error_m"])
    sorted_rts = np.sort(pooled_df["raim_rts_horizontal_error_m"])
    p_cdf = np.linspace(0, 1, len(sorted_base))

    base_rms = np.sqrt(np.mean(sorted_base**2))
    rts_rms = np.sqrt(np.mean(sorted_rts**2))

    ax4.plot(sorted_base, p_cdf, color="#E74C3C", lw=2, label=f"Stage 1 Baseline (RMS: {base_rms:.3f}m)")
    ax4.plot(sorted_rts, p_cdf, color="#27AE60", lw=2.5, label=f"RAIM Gated RTS (RMS: {rts_rms:.3f}m)")
    ax4.axvline(1.0, color="gray", linestyle=":", label="1.0m Sub-meter Threshold")

    ax4.set_xlabel("Horizontal Error (meters)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Cumulative Probability (CDF)", fontsize=11, fontweight="bold")
    ax4.set_title("Pooled CDF Error Distribution", fontsize=12, fontweight="bold")
    ax4.set_xlim(0, 3.0)
    ax4.set_ylim(0, 1.02)
    ax4.legend(loc="lower right", frameon=True, facecolor="white")
    ax4.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/raim_gating_analysis.png", dpi=300)
    plt.close()
    print("✓ Saved results/raim_gating_analysis.png")


if __name__ == "__main__":
    main()
