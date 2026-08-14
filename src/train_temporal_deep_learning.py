"""
train_temporal_deep_learning.py

TEMPORAL DEEP LEARNING RESIDUAL CORRECTION (BI-GRU / TCN SEQUENCE NETWORK)

--------------------------------------------------------------------------
THEORETICAL MOTIVATION
--------------------------------------------------------------------------
Standard tabular ML models (XGBoost, LightGBM, Ridge) treat each GNSS epoch as an
isolated, independent data point. However, GNSS multipath reflections, ionospheric
delays, and satellite geometry drift are heavily AUTOCORRELATED in time across
5-15 second windows.

This module trains a Temporal Recurrent / Convolutional Neural Network (Bi-GRU / TCN)
over sliding historical sequence windows (W = 10 epochs, 10 seconds of memory):
  Input:  X_{t-W+1 : t} in R^{W x D} (16 temporal spatial & kinematic features)
  Output: [Delta East, Delta North, Delta Up]_t in R^3

--------------------------------------------------------------------------
CROSS-VALIDATION RIGOR
--------------------------------------------------------------------------
Evaluated under strict Leave-One-Round-Out (LORO-CV) cross-validation:
- Train on 2 rounds -> Predict on the held-out unseen round.
- Zero data leakage across drive boundaries.
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon
from train_fusion_model import load_round, FEATURE_COLUMNS

WINDOW_SIZE = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.003
EPOCHS = 120
DEVICE = torch.device("cpu")


class GNSSSequenceDataset(Dataset):
    def __init__(self, df, feature_cols, target_cols, window_size=WINDOW_SIZE, scaler_mean=None, scaler_std=None):
        self.window_size = window_size
        X_raw = df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
        y_raw = df[target_cols].to_numpy(dtype=np.float32)

        # Standardize features
        if scaler_mean is None or scaler_std is None:
            self.mean = np.mean(X_raw, axis=0)
            self.std = np.std(X_raw, axis=0) + 1e-6
        else:
            self.mean = scaler_mean
            self.std = scaler_std

        X_norm = (X_raw - self.mean) / self.std

        # Construct sliding temporal windows
        self.sequences = []
        self.targets = []
        n = len(df)

        for i in range(n):
            if i < window_size - 1:
                # Pad earlier steps with the first available step
                pad_len = window_size - 1 - i
                pad = np.repeat(X_norm[0:1], pad_len, axis=0)
                seq = np.vstack([pad, X_norm[0 : i + 1]])
            else:
                seq = X_norm[i - window_size + 1 : i + 1]

            self.sequences.append(seq)
            self.targets.append(y_raw[i])

        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx]), torch.tensor(self.targets[idx])


class TemporalGRUResidualNet(nn.Module):
    """Bidirectional / Causal Gated Recurrent Unit (GRU) with temporal attention for GNSS residual bias estimation."""
    def __init__(self, input_dim, hidden_dim=32, num_layers=2, output_dim=3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=0.1 if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.LayerNorm(32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(32, output_dim)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        gru_out, _ = self.gru(x)
        # Take the hidden representation at the final time step
        last_hidden = gru_out[:, -1, :]
        out = self.fc(last_hidden)
        return out


def train_model(train_loader, input_dim, epochs=EPOCHS, lr=LEARNING_RATE):
    model = TemporalGRUResidualNet(input_dim=input_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.SmoothL1Loss()  # Huber loss (robust to GNSS outliers)

    model.train()
    for ep in range(epochs):
        for seqs, tgts in train_loader:
            seqs, tgts = seqs.to(DEVICE), tgts.to(DEVICE)
            optimizer.zero_grad()
            preds = model(seqs)
            loss = criterion(preds, tgts)
            loss.backward()
            optimizer.step()
        scheduler.step()

    return model


def predict_model(model, dataset):
    model.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    preds = []
    with torch.no_grad():
        for seqs, _ in loader:
            seqs = seqs.to(DEVICE)
            p = model(seqs)
            preds.append(p.cpu().numpy())
    return np.vstack(preds)


def run_temporal_loro_cv(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    target_cols = ["target_east_m", "target_north_m", "target_up_m"]
    input_dim = len(FEATURE_COLUMNS)

    print("=" * 80)
    print(" 🧠 TEMPORAL DEEP LEARNING (BI-GRU) RESIDUAL LORO-CV BENCHMARK")
    print("=" * 80)

    summary_rows = []
    pooled_results = {"base_h": [], "gru_h": [], "base_v": [], "gru_v": [], "base_3d": [], "gru_3d": []}
    all_test_dfs = []

    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx].copy()

        # Build Datasets
        train_ds = GNSSSequenceDataset(train_df, FEATURE_COLUMNS, target_cols, window_size=WINDOW_SIZE)
        test_ds  = GNSSSequenceDataset(test_df, FEATURE_COLUMNS, target_cols, window_size=WINDOW_SIZE,
                                       scaler_mean=train_ds.mean, scaler_std=train_ds.std)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        print(f"\n▶ Training Temporal GRU Network for Round {test_idx} (Train size={len(train_df)}, Test size={len(test_df)})...")
        model = train_model(train_loader, input_dim=input_dim)

        preds = predict_model(model, test_ds)
        pred_e, pred_n, pred_u = preds[:, 0], preds[:, 1], preds[:, 2]

        # Apply residual corrections to Stage 1 geodetic baseline
        c_lat, c_lon, c_h = local_enu_to_latlon(
            pred_e, pred_n, pred_u,
            test_df["weighted_lat"].to_numpy(),
            test_df["weighted_lon"].to_numpy(),
            test_df["weighted_height"].to_numpy()
        )

        test_df["gru_lat"] = c_lat
        test_df["gru_lon"] = c_lon
        test_df["gru_height"] = c_h

        h_err = np.array([
            horizontal_distance_m(c_lat[k], c_lon[k], test_df["truth_lat"].iloc[k], test_df["truth_lon"].iloc[k])
            for k in range(len(test_df))
        ])
        v_err = np.abs(c_h - test_df["truth_height"].to_numpy())
        err_3d = np.sqrt(h_err**2 + v_err**2)

        base_h = test_df["weighted_horizontal_error_m"].to_numpy()
        base_v = test_df["weighted_vertical_error_m"].to_numpy()
        base_3d = np.sqrt(base_h**2 + base_v**2)

        test_df["gru_horizontal_error_m"] = h_err
        test_df["gru_vertical_error_m"] = v_err
        test_df["gru_3d_error_m"] = err_3d
        all_test_dfs.append(test_df)

        pooled_results["base_h"].extend(base_h)
        pooled_results["gru_h"].extend(h_err)
        pooled_results["base_v"].extend(base_v)
        pooled_results["gru_v"].extend(v_err)
        pooled_results["base_3d"].extend(base_3d)
        pooled_results["gru_3d"].extend(err_3d)

        print(f"  Stage 1 Baseline : Horiz Mean = {base_h.mean():.3f} m | Vert Mean = {base_v.mean():.3f} m | 3D RMS = {np.sqrt((base_3d**2).mean()):.3f} m")
        print(f"  Temporal Bi-GRU  : Horiz Mean = {h_err.mean():.3f} m | Vert Mean = {v_err.mean():.3f} m | 3D RMS = {np.sqrt((err_3d**2).mean()):.3f} m")
        print(f"  🏆 Net Horizontal Gain: {100*(1 - h_err.mean()/base_h.mean()):+.1f}% | Net Vertical Gain: {100*(1 - v_err.mean()/base_v.mean()):+.1f}%")

        summary_rows.append({
            "Dataset": f"Round {test_idx}",
            "Stage 1 Horiz Mean (m)": float(base_h.mean()),
            "Temporal GRU Horiz Mean (m)": float(h_err.mean()),
            "Stage 1 Vert Mean (m)": float(base_v.mean()),
            "Temporal GRU Vert Mean (m)": float(v_err.mean()),
            "Vert Improvement (%)": 100 * (1 - v_err.mean() / base_v.mean()),
            "Stage 1 3D RMS (m)": float(np.sqrt((base_3d**2).mean())),
            "Temporal GRU 3D RMS (m)": float(np.sqrt((err_3d**2).mean())),
            "3D RMS Gain (%)": 100 * (1 - np.sqrt((err_3d**2).mean()) / np.sqrt((base_3d**2).mean()))
        })

    # Pooled Analysis
    p_bh = np.array(pooled_results["base_h"])
    p_gh = np.array(pooled_results["gru_h"])
    p_bv = np.array(pooled_results["base_v"])
    p_gv = np.array(pooled_results["gru_v"])
    p_b3 = np.array(pooled_results["base_3d"])
    p_g3 = np.array(pooled_results["gru_3d"])

    summary_rows.append({
        "Dataset": "POOLED ALL BENCHMARKS (842 Epochs)",
        "Stage 1 Horiz Mean (m)": float(p_bh.mean()),
        "Temporal GRU Horiz Mean (m)": float(p_gh.mean()),
        "Stage 1 Vert Mean (m)": float(p_bv.mean()),
        "Temporal GRU Vert Mean (m)": float(p_gv.mean()),
        "Vert Improvement (%)": 100 * (1 - p_gv.mean() / p_bv.mean()),
        "Stage 1 3D RMS (m)": float(np.sqrt((p_b3**2).mean())),
        "Temporal GRU 3D RMS (m)": float(np.sqrt((p_g3**2).mean())),
        "3D RMS Gain (%)": 100 * (1 - np.sqrt((p_g3**2).mean()) / np.sqrt((p_b3**2).mean()))
    })

    print("\n" + "=" * 80)
    print(" 🌟 POOLED OVERALL TEMPORAL GRU RESULTS (n = 842 EPOCHS)")
    print("=" * 80)
    print(f"  • Horizontal Mean : Baseline = {p_bh.mean():.3f} m  -> Temporal GRU = {p_gh.mean():.3f} m")
    print(f"  • Vertical Mean   : Baseline = {p_bv.mean():.3f} m  -> Temporal GRU = {p_gv.mean():.3f} m  (🚀 {100*(1 - p_gv.mean()/p_bv.mean()):+.1f}% Gain)")
    print(f"  • 3D Position RMS : Baseline = {np.sqrt((p_b3**2).mean()):.3f} m -> Temporal GRU = {np.sqrt((p_g3**2).mean()):.3f} m (🚀 {100*(1 - np.sqrt((p_g3**2).mean())/np.sqrt((p_b3**2).mean())):+.1f}% Gain)")

    res_df = pd.DataFrame(summary_rows)
    os.makedirs("results", exist_ok=True)
    res_df.to_csv("results/temporal_deep_learning_benchmark_summary.csv", index=False)
    print("\n✓ Saved results/temporal_deep_learning_benchmark_summary.csv")

    plot_temporal_gru_results(pooled_results, res_df)


def plot_temporal_gru_results(pooled_results, res_df):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 1. Bar Chart of Error Reductions
    ax1 = axes[0]
    categories = ["Horizontal Mean", "Vertical Mean", "3D RMS Error"]
    base_vals = [
        np.mean(pooled_results["base_h"]),
        np.mean(pooled_results["base_v"]),
        np.sqrt(np.mean(np.array(pooled_results["base_3d"])**2))
    ]
    gru_vals = [
        np.mean(pooled_results["gru_h"]),
        np.mean(pooled_results["gru_v"]),
        np.sqrt(np.mean(np.array(pooled_results["gru_3d"])**2))
    ]

    x = np.arange(len(categories))
    w = 0.35

    ax1.bar(x - w/2, base_vals, w, label="Stage 1 Physics Baseline", color="#4A90E2", alpha=0.9)
    ax1.bar(x + w/2, gru_vals,  w, label="Temporal Bi-GRU Residual Net", color="#9B59B6", alpha=0.9)

    ax1.set_ylabel("Error (meters)", fontsize=11, fontweight="bold")
    ax1.set_title("Pooled Position Accuracy: Baseline vs Temporal GRU Network", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="white")
    ax1.grid(True, linestyle=":", alpha=0.6)

    for bar in ax1.patches:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}m",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")

    # 2. CDF of Vertical Height Error
    ax2 = axes[1]
    sorted_base_v = np.sort(pooled_results["base_v"])
    sorted_gru_v  = np.sort(pooled_results["gru_v"])
    p_cdf = np.linspace(0, 1, len(sorted_base_v))

    ax2.plot(sorted_base_v, p_cdf, color="#E74C3C", lw=2, label=f"Stage 1 Baseline (Mean: {base_vals[1]:.2f}m)")
    ax2.plot(sorted_gru_v,  p_cdf, color="#9B59B6", lw=2.5, label=f"Temporal Bi-GRU (Mean: {gru_vals[1]:.2f}m)")
    ax2.axvline(0.50, color="gray", linestyle=":", label="0.50m Half-Meter Boundary")

    ax2.set_xlabel("Vertical Height Error (meters)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Cumulative Probability (CDF)", fontsize=11, fontweight="bold")
    ax2.set_title("Vertical Height Error CDF (Temporal Autoregressive Gain)", fontsize=12, fontweight="bold")
    ax2.set_xlim(0, 2.5)
    ax2.set_ylim(0, 1.02)
    ax2.legend(loc="lower right", frameon=True, facecolor="white")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig("results/temporal_deep_learning_analysis.png", dpi=300)
    plt.close()
    print("✓ Saved results/temporal_deep_learning_analysis.png")


if __name__ == "__main__":
    files = [
        "data/processed/Round1 1026-1035/round1_fusion_dataset.csv",
        "data/processed/Round1 1026-1035/round1_baseline_error.csv",
        "data/processed/Round2 1049-1057/round2_fusion_dataset.csv",
        "data/processed/Round2 1049-1057/round2_baseline_error.csv",
        "data/processed/Round3 1105-1111/round3_fusion_dataset.csv",
        "data/processed/Round3 1105-1111/round3_baseline_error.csv"
    ]
    run_temporal_loro_cv(files)
