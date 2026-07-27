"""
plot_part3_failed_experiments.py

Generates a dedicated, publication-quality visualization comparing the Stage 1 Physics Baseline
against all 6 failed horizontal experiments described in Part 3 of the report:
1. XGBoost Horizontal Residuals (1.007m)
2. Ridge Regression Linear Regularization (1.373m)
3. Expanded Feature Set - 37 Features (1.160m)
4. Adaptive Kalman Filtering (0.849m)
5. NMEA Satellite Features - SNR/PDOP (0.993m)
6. OpenStreetMap Map Matching (~128m RMS due to unmapped Karachi track)
"""

import os
import matplotlib.pyplot as plt
import numpy as np

# Create results directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# Data definition
experiments = [
    "Stage 1 Baseline\n(Physics Weighted)",
    "Exp 1: XGBoost\nHoriz Residuals",
    "Exp 2: Ridge\nRegression",
    "Exp 3: Expanded\n37 Features",
    "Exp 4: Adaptive\nKalman Filter",
    "Exp 6: NMEA SNR\n& PDOP Features"
]

horiz_rms = [0.850, 1.007, 1.373, 1.160, 0.849, 0.993]
status = ["BASELINE", "FAILED (+18.5%)", "FAILED (+61.5%)", "FAILED (+36.5%)", "NEGLIGIBLE (-0.1%)", "MARGINAL (+16.8%)"]
colors = ['#27ae60', '#e74c3c', '#c0392b', '#e67e22', '#2980b9', '#d35400']

# Create figure with 2 subplots (Main experiments + OSM Map Match Outlier Callout)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=300, gridspec_kw={'width_ratios': [3, 1.2]})

# -----------------------------------------------------------------------------
# Subplot 1: In-Bounds Horizontal Experiments vs Baseline (0.85m Wall)
# -----------------------------------------------------------------------------
x = np.arange(len(experiments))
width = 0.55

bars = ax1.bar(x, horiz_rms, width, color=colors, edgecolor='black', linewidth=0.8, zorder=3)

# Horizontal baseline line at 0.850m
ax1.axhline(0.850, color='#27ae60', linestyle='--', linewidth=1.5, label='Stage 1 Physics Baseline (0.850m Wall)', zorder=4)

ax1.set_ylabel('Horizontal RMS Error (Meters)', fontsize=12, fontweight='bold')
ax1.set_title('Part 3: Horizontal Barrier (0.85m Ceiling) — Failed Experiments vs Stage 1 Baseline', fontsize=13, fontweight='bold', pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(experiments, fontsize=9.5, fontweight='bold')
ax1.set_ylim(0, 1.65)
ax1.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
ax1.legend(loc='upper left', fontsize=10)

# Add exact value labels and status tags above bars
for bar, val, st in zip(bars, horiz_rms, status):
    height = bar.get_height()
    ax1.annotate(f'{val:.3f}m\n({st})',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=8.5, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", lw=0.5, alpha=0.85))

# Annotate Root Cause Insight
ax1.text(0.5, 0.82, 
         "KEY INSIGHT: Post-Stage 1 horizontal errors stem from non-deterministic multipath reflection noise.\n"
         "ML models overfit random noise patterns, degrading accuracy beyond the 0.85m physical ceiling.",
         transform=ax1.transAxes, ha='center', fontsize=9.5, fontstyle='italic',
         bbox=dict(boxstyle="round,pad=0.5", fc="#fefeec", ec="#f39c12", lw=1.2))

# -----------------------------------------------------------------------------
# Subplot 2: OpenStreetMap Map Matching Catastrophic Off-Track Callout
# -----------------------------------------------------------------------------
osm_names = ["Stage 1 Baseline", "Exp 5: OSM\nMap Matching"]
osm_errors = [0.850, 128.0]
osm_colors = ['#27ae60', '#8e44ad']

bars_osm = ax2.bar(osm_names, osm_errors, width=0.45, color=osm_colors, edgecolor='black', linewidth=0.8, zorder=3)
ax2.set_yscale('log')
ax2.set_ylabel('Horizontal Error (Meters - Log Scale)', fontsize=11, fontweight='bold')
ax2.set_title('Exp 5: OSM Map Matching\nCatastrophic Failure', fontsize=11, fontweight='bold', pad=15)
ax2.grid(axis='y', which='both', linestyle='--', alpha=0.5, zorder=0)

for bar, val in zip(bars_osm, osm_errors):
    height = bar.get_height()
    ax2.annotate(f'{val:.1f}m',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=9, fontweight='bold')

ax2.text(0.5, 0.35, 
         "ROOT CAUSE:\nKarachi test track was\nunmapped in OSM.\nNearest mapped road was\n85–115 meters away!",
         transform=ax2.transAxes, ha='center', fontsize=8.5,
         bbox=dict(boxstyle="round,pad=0.4", fc="#f9ebea", ec="#c0392b", lw=1.0))

plt.tight_layout()
output_file = "results/part3_failed_experiments_comparison.png"
plt.savefig(output_file, dpi=300)
print(f"Successfully generated {output_file}")
