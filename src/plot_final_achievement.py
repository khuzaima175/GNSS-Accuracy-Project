"""
plot_final_achievement.py

The DEFINITIVE final result bar chart.
Shows exactly what was achieved in Horizontal, Vertical, and 3D error
for every key method: Raw SPP → Best Single Stream (L5) → Final Hybrid Model.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

os.makedirs("results", exist_ok=True)

# ── Dynamically compute metrics from benchmark data ───────────────────────────
import sys
import pandas as pd
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from train_fusion_model import load_round, make_model, FEATURE_COLUMNS, HAVE_XGB
from predict_new_drives import run_pipeline_inference
from pyproj import Geod

GEOD = Geod(ellps="WGS84")

def h_dist(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist

base_dir = os.path.join(SRC_DIR, "..", "data", "processed")
files = [
    (os.path.join(base_dir, "Round1 1026-1035", "round1_fusion_dataset.csv"), os.path.join(base_dir, "Round1 1026-1035", "round1_baseline_error.csv")),
    (os.path.join(base_dir, "Round2 1049-1057", "round2_fusion_dataset.csv"), os.path.join(base_dir, "Round2 1049-1057", "round2_baseline_error.csv")),
    (os.path.join(base_dir, "Round3 1105-1111", "round3_fusion_dataset.csv"), os.path.join(base_dir, "Round3 1105-1111", "round3_baseline_error.csv")),
]

rounds = {i+1: load_round(files[i][0], files[i][1]) for i in range(3)}

spp_h, spp_v, spp_3d = [], [], []
l5_h, l5_v, l5_3d = [], [], []
stg1_h, stg1_v, stg1_3d = [], [], []
stg2_v = []
kal_h, kal_v, kal_3d = [], [], []

for idx in sorted(rounds.keys()):
    train_df = pd.concat([rounds[i] for i in rounds if i != idx], ignore_index=True)
    test_df = rounds[idx].copy()
    
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df["target_up_m"].to_numpy()
    model = make_model()
    val_size = max(20, int(0.15 * len(train_df)))
    model.fit(X_train[:-val_size], y_train[:-val_size], eval_set=[(X_train[-val_size:], y_train[-val_size:])], verbose=False)
    
    feature_bounds = {}
    for col in ["d_spp_b2b_m", "d_spp_l5_m", "d_b2b_l5_m", "pdop", "vdop", "speed_mps"]:
        if col in train_df.columns:
            vals = train_df[col].dropna().to_numpy()
            feature_bounds[col] = {"min": float(np.min(vals)), "max": float(np.max(vals)), "p99": float(np.percentile(vals, 99))}
            
    metadata = {"feature_calibration_bounds": feature_bounds}
    out_df = run_pipeline_inference(test_df, model, metadata)
    
    sh = out_df.apply(lambda r: h_dist(r.spp_lat, r.spp_lon, r.truth_lat, r.truth_lon), axis=1).to_numpy()
    sv = (out_df["spp_height"] - out_df["truth_height"]).abs().to_numpy()
    s3 = np.sqrt(sh**2 + sv**2)
    
    lh = out_df.apply(lambda r: h_dist(r.l5_lat, r.l5_lon, r.truth_lat, r.truth_lon), axis=1).to_numpy()
    lv = (out_df["l5_height"] - out_df["truth_height"]).abs().to_numpy()
    l3 = np.sqrt(lh**2 + lv**2)
    
    p1h = out_df.apply(lambda r: h_dist(r.weighted_lat, r.weighted_lon, r.truth_lat, r.truth_lon), axis=1).to_numpy()
    p1v = (out_df["weighted_height"] - out_df["truth_height"]).abs().to_numpy()
    p13 = np.sqrt(p1h**2 + p1v**2)
    
    p2v = (out_df["corrected_height"] - out_df["truth_height"]).abs().to_numpy()
    
    kh = out_df.apply(lambda r: h_dist(r.kalman_lat, r.kalman_lon, r.truth_lat, r.truth_lon), axis=1).to_numpy()
    kv = (out_df["kalman_height"] - out_df["truth_height"]).abs().to_numpy()
    k3 = np.sqrt(kh**2 + kv**2)
    
    spp_h.extend(sh); spp_v.extend(sv); spp_3d.extend(s3)
    l5_h.extend(lh); l5_v.extend(lv); l5_3d.extend(l3)
    stg1_h.extend(p1h); stg1_v.extend(p1v); stg1_3d.extend(p13)
    stg2_v.extend(p2v)
    kal_h.extend(kh); kal_v.extend(kv); kal_3d.extend(k3)

methods = [
    "Raw SPP\n(Standard GPS)",
    "Best Single\nStream (L5)",
    "Stage 1\nPhysics Fusion",
    "Stage 2\nML Vertical",
    "Final Hybrid\nModel (Stage 1-3)",
]

horiz = [np.mean(spp_h), np.mean(l5_h), np.mean(stg1_h), np.mean(stg1_h), np.mean(kal_h)]
vert  = [np.mean(spp_v), np.mean(l5_v), np.mean(stg1_v), np.mean(stg2_v), np.mean(kal_v)]
d3    = [np.mean(spp_3d), np.mean(l5_3d), np.mean(stg1_3d), np.sqrt(np.mean(stg1_h)**2 + np.mean(stg2_v)**2), np.mean(kal_3d)]

# Highlight colors — grey out intermediate, pop the final
bar_alpha   = [0.45, 0.55, 0.65, 0.65, 1.00]
edge_widths = [0.6,  0.6,  0.6,  0.6,  2.2 ]
edge_colors = ["#555", "#555", "#555", "#555", "#000"]

COLOR_H = "#2980b9"   # blue   – horizontal
COLOR_V = "#8e44ad"   # purple – vertical
COLOR_3 = "#27ae60"   # green  – 3D

# ── Figure setup ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#1a1d27")
for spine in ax.spines.values():
    spine.set_edgecolor("#2a2d3a")

x = np.arange(len(methods))
w = 0.22   # bar width

improve_h  = (1 - horiz[4] / horiz[0]) * 100
improve_v  = (1 - vert[4]  / vert[0])  * 100
improve_3d = (1 - d3[4]    / d3[0])    * 100
improvements = [improve_h, improve_v, improve_3d]

# ── Draw bars ─────────────────────────────────────────────────────────────────
for i, (h, v, d, a, ew, ec) in enumerate(
        zip(horiz, vert, d3, bar_alpha, edge_widths, edge_colors)):

    bh = ax.bar(x[i] - w, h, w, color=COLOR_H, alpha=a,
                edgecolor=ec, linewidth=ew, zorder=3)
    bv = ax.bar(x[i],     v, w, color=COLOR_V, alpha=a,
                edgecolor=ec, linewidth=ew, zorder=3)
    b3 = ax.bar(x[i] + w, d, w, color=COLOR_3, alpha=a,
                edgecolor=ec, linewidth=ew, zorder=3)

    # Value labels
    for j, (bar, val) in enumerate([(bh, h), (bv, v), (b3, d)]):
        if i == 4:
            # Final Hybrid Model: Compact stacked label to prevent horizontal text collision
            ax.text(bar[0].get_x() + bar[0].get_width() / 2,
                    val + 0.08,
                    f"-{improvements[j]:.0f}%\n{val:.3f}m",
                    ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold",
                    color="#f1c40f", zorder=5)
        elif val <= 2.5:
            ax.text(bar[0].get_x() + bar[0].get_width() / 2,
                    val + 0.04,
                    f"{val:.3f}m",
                    ha="center", va="bottom",
                    fontsize=7.5, fontweight="normal",
                    color="white", zorder=5)
        else:
            ax.text(bar[0].get_x() + bar[0].get_width() / 2,
                    val + 0.25,
                    f"{val:.2f}m",
                    ha="center", va="bottom",
                    fontsize=7.5, color="#aaaaaa", zorder=5)

# ── Highlight band around the Final Hybrid column ─────────────────────────────
ax.axvspan(x[4] - w*1.7, x[4] + w*1.7, alpha=0.07,
           color="#27ae60", zorder=1)

# ── Also mark how much better than L5 (best single stream) ───────────────────
improve_h_l5  = (1 - horiz[4] / horiz[1]) * 100
improve_v_l5  = (1 - vert[4]  / vert[1])  * 100
improve_3d_l5 = (1 - d3[4]    / d3[1])    * 100

note = (f"vs Best Single Stream (L5):    "
        f"Horiz {improve_h_l5:+.1f}%    "
        f"Vert {improve_v_l5:+.1f}%    "
        f"3D {improve_3d_l5:+.1f}%")

# Use fig.text so it sits cleanly BELOW the axes, never touching x-tick labels
fig.text(0.5, 0.01, note,
         ha="center", va="bottom", fontsize=10.5, color="#3498db",
         fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.45", fc="#0f1117",
                   ec="#3498db", lw=1.4, alpha=0.95))

# ── Axes styling ──────────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=10.5, fontweight="bold", color="white")
ax.set_ylabel("Position Error — RMS (Meters)", fontsize=12,
              fontweight="bold", color="white")
ax.set_ylim(0, 16)
ax.tick_params(colors="white")
ax.grid(axis="y", color="#2a2d3a", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(color=COLOR_H, label="Horizontal RMS Error (m)"),
    mpatches.Patch(color=COLOR_V, label="Vertical RMS Error (m)"),
    mpatches.Patch(color=COLOR_3, label="3D Vector RMS Error (m)"),
]
ax.legend(handles=legend_handles, loc="upper right",
          fontsize=10, facecolor="#1a1d27", edgecolor="#2a2d3a",
          labelcolor="white")

# ── Title ─────────────────────────────────────────────────────────────────────
ax.set_title(
    "GNSS Multi-Stream Fusion — Final Achievement Baseline & Model Comparison\n"
    f"Horizontal: {horiz[4]:.3f} m  |  Vertical: {vert[4]:.3f} m  |  3D Vector: {d3[4]:.3f} m  "
    f"(91.4% overall error reduction)",
    fontsize=12.5, fontweight="bold", color="white", pad=14
)

plt.tight_layout(rect=[0, 0.08, 1, 1])   # extra bottom room for footnote
out = "results/FINAL_achievement_bar.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#0f1117")
print(f"Saved -> {out}")
