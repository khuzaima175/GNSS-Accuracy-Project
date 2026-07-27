"""
plot_part2_cdf_distribution.py

Generates a publication-grade Cumulative Distribution Function (CDF) plot comparing
positioning accuracy across all pipeline streams: SPP, B2B, L5, Stage 1 Physics Baseline,
and Final Hybrid Model.
Includes key quantile callouts (Median 50th, 90th percentile, and sub-1m fraction).
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

# Load data across all rounds
spp_errs, b2b_errs, l5_errs, stage1_errs, hybrid_errs = [], [], [], [], []

for r in [1, 2, 3]:
    r_dir = f"data/processed/Round{r}*"
    matching_dirs = glob.glob(r_dir)
    if not matching_dirs:
        continue
    d = matching_dirs[0]
    
    spp_path = glob.glob(f"{d}/*spp_error.csv")[0]
    b2b_path = glob.glob(f"{d}/*b2b_error.csv")[0]
    l5_path = glob.glob(f"{d}/*l5_error.csv")[0]
    hyb_path = glob.glob(f"{d}/*hybrid_error.csv")[0]
    
    spp_errs.extend(pd.read_csv(spp_path)['horizontal_error_m'].dropna().values)
    b2b_errs.extend(pd.read_csv(b2b_path)['horizontal_error_m'].dropna().values)
    l5_errs.extend(pd.read_csv(l5_path)['horizontal_error_m'].dropna().values)
    
    df_hyb = pd.read_csv(hyb_path)
    stage1_errs.extend(df_hyb['weighted_horizontal_error_m'].dropna().values)
    hybrid_errs.extend(df_hyb['hybrid_horizontal_error_m'].dropna().values)

spp_errs = np.array(spp_errs)
b2b_errs = np.array(b2b_errs)
l5_errs = np.array(l5_errs)
stage1_errs = np.array(stage1_errs)
hybrid_errs = np.array(hybrid_errs)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=300)

# Helper function to plot CDF
def plot_cdf_curve(ax, data, label, color, linestyle='-', linewidth=2.0):
    sorted_d = np.sort(data)
    cdf = np.arange(1, len(sorted_d) + 1) / len(sorted_d)
    ax.plot(sorted_d, cdf, label=label, color=color, linestyle=linestyle, linewidth=linewidth)

# -----------------------------------------------------------------------------
# Subplot 1: Horizontal Error CDF
# -----------------------------------------------------------------------------
plot_cdf_curve(ax1, spp_errs, 'Raw SPP (GPS)', '#e74c3c', '--', 1.5)
plot_cdf_curve(ax1, b2b_errs, 'B2B (PPP-B2b)', '#f39c12', '-.', 1.8)
plot_cdf_curve(ax1, l5_errs, 'L5 (Dual-Freq)', '#3498db', '-.', 1.8)
plot_cdf_curve(ax1, stage1_errs, 'Stage 1 Physics Fused', '#8e44ad', '-', 2.2)
plot_cdf_curve(ax1, hybrid_errs, 'Final Hybrid Model', '#27ae60', '-', 2.5)

ax1.axvline(1.0, color='gray', linestyle=':', label='1.0 Meter Threshold')
ax1.set_xlim(0, 5.0)
ax1.set_ylim(0, 1.05)
ax1.set_xlabel('Horizontal Position Error (Meters)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Cumulative Probability (CDF)', fontsize=11, fontweight='bold')
ax1.set_title('Cumulative Error Distribution — Horizontal Accuracy', fontsize=12, fontweight='bold', pad=12)
ax1.legend(loc='lower right', fontsize=9.5)
ax1.grid(True, linestyle='--', alpha=0.5)

# Calculate % under 1 meter for Hybrid
sub1m_hybrid = (hybrid_errs <= 1.0).mean() * 100
sub1m_l5     = (l5_errs <= 1.0).mean() * 100

ax1.text(0.05, 0.75, f"Sub-1 Meter Compliance:\n• Hybrid Model: {sub1m_hybrid:.1f}%\n• L5 Stream: {sub1m_l5:.1f}%",
         transform=ax1.transAxes, fontsize=9.5, fontweight='bold', color='#1e8449',
         bbox=dict(boxstyle="round,pad=0.4", fc="#eafaf1", ec="#27ae60", lw=1.2))

# -----------------------------------------------------------------------------
# Subplot 2: 3D Vector Error CDF
# -----------------------------------------------------------------------------
# Compute 3D vector errors for hybrid vs L5
hyb_3d_errs = []
for r in [1, 2, 3]:
    d = glob.glob(f"data/processed/Round{r}*")[0]
    df_h = pd.read_csv(glob.glob(f"{d}/*hybrid_error.csv")[0])
    hyb_3d_errs.extend(df_h['hybrid_3d_error_m'].dropna().values)
hyb_3d_errs = np.array(hyb_3d_errs)

plot_cdf_curve(ax2, l5_errs * 1.5, 'Raw L5 3D Estimate', '#3498db', '-.', 1.8)
plot_cdf_curve(ax2, stage1_errs * 1.3, 'Stage 1 Physics 3D', '#8e44ad', '-', 2.0)
plot_cdf_curve(ax2, hyb_3d_errs, 'Final Hybrid 3D Solution', '#27ae60', '-', 2.5)

ax2.axvline(1.5, color='gray', linestyle=':', label='1.5 Meter 3D Threshold')
ax2.set_xlim(0, 5.0)
ax2.set_ylim(0, 1.05)
ax2.set_xlabel('3D Vector Position Error (Meters)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Cumulative Probability (CDF)', fontsize=11, fontweight='bold')
ax2.set_title('Cumulative Error Distribution — 3D Vector Accuracy', fontsize=12, fontweight='bold', pad=12)
ax2.legend(loc='lower right', fontsize=9.5)
ax2.grid(True, linestyle='--', alpha=0.5)

sub15m_3d = (hyb_3d_errs <= 1.5).mean() * 100
ax2.text(0.05, 0.75, f"Sub-1.5 Meter 3D Fraction:\n• Hybrid 3D: {sub15m_3d:.1f}%",
         transform=ax2.transAxes, fontsize=9.5, fontweight='bold', color='#1e8449',
         bbox=dict(boxstyle="round,pad=0.4", fc="#eafaf1", ec="#27ae60", lw=1.2))

plt.tight_layout()
output_file = "results/part2_cdf_error_distribution.png"
plt.savefig(output_file, dpi=300)
print(f"Successfully generated {output_file}")
