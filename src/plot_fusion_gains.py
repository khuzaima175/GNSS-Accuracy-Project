"""
plot_fusion_gains.py

Generates clear, publication-quality bar graphs illustrating the positioning
accuracy achievements (Horizontal, Vertical, and 3D mean errors) across all
pipeline stages: Raw SPP, Raw B2B, Raw L5, Stage 1 Physics Baseline, Stage 2 ML
Fusion, Stage 3 Kalman Filter, and Stage 3 Hybrid Solution.
"""

import os
import matplotlib.pyplot as plt
import numpy as np

# Create results directory if it doesn't exist
os.makedirs("results", exist_ok=True)

# Data Definition
stages = [
    "Raw SPP\n(Basic)",
    "Raw B2B\n(BeiDou PPP)",
    "Raw L5\n(Dual-Freq)",
    "Stage 1\n(Physics)",
    "Stage 2\n(XGBoost ML)",
    "Stage 3\n(Kalman)",
    "Stage 3 Hybrid\n(Final)"
]

horiz_errors = [10.89, 1.40, 0.92, 0.850, 1.007, 0.849, 0.850]
vert_errors  = [8.45,  2.28, 1.45, 1.029, 0.641, 1.028, 0.641]
err_3d       = [13.78, 2.67, 1.71, 1.334, 1.194, 1.333, 1.065]

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

# Colors Palette
colors_h = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db', '#9b59b6', '#1abc9c']
colors_v = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#2ecc71', '#9b59b6', '#27ae60']

# -------------------------------------------------------------
# Plot 1: All Stages Overview (Including Raw SPP)
# -------------------------------------------------------------
x = np.arange(len(stages))
width = 0.25

rects1 = ax1.bar(x - width, horiz_errors, width, label='Horizontal Mean Error (m)', color='#2b5c8f')
rects2 = ax1.bar(x, vert_errors, width, label='Vertical Mean Error (m)', color='#e056fd')
rects3 = ax1.bar(x + width, err_3d, width, label='3D Mean Error (m)', color='#00b894')

ax1.set_ylabel('Mean Position Error (Meters)', fontsize=12, fontweight='bold')
ax1.set_title('Overall Pipeline Progression (All Stages)', fontsize=14, fontweight='bold', pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(stages, fontsize=9, fontweight='bold')
ax1.legend(fontsize=10, loc='upper right')
ax1.set_ylim(0, 15)

# Add values above bars for Overview Plot
for rect in rects1 + rects2 + rects3:
    height = rect.get_height()
    if height > 0:
        ax1.annotate(f'{height:.2f}m',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=7, rotation=45)

# -------------------------------------------------------------
# Plot 2: Zoomed-in Fusion Stages (Stage 1 vs Stage 2 vs Stage 3 vs Hybrid)
# -------------------------------------------------------------
fusion_stages = [
    "Raw L5\n(Best Single)",
    "Stage 1\n(Physics Fusion)",
    "Stage 2\n(ML Residual)",
    "Stage 3\n(Kalman Refinement)",
    "Stage 3 Hybrid\n(Final Best)"
]

f_horiz = [0.92, 0.850, 1.007, 0.849, 0.850]
f_vert  = [1.45, 1.029, 0.641, 1.028, 0.641]
f_3d    = [1.71, 1.334, 1.194, 1.333, 1.065]

xf = np.arange(len(fusion_stages))
rects_f1 = ax2.bar(xf - width, f_horiz, width, label='Horizontal Error (m)', color='#2980b9')
rects_f2 = ax2.bar(xf, f_vert, width, label='Vertical Error (m)', color='#8e44ad')
rects_f3 = ax2.bar(xf + width, f_3d, width, label='3D Error (m)', color='#27ae60')

ax2.set_ylabel('Mean Position Error (Meters)', fontsize=12, fontweight='bold')
ax2.set_title('Sub-Meter Accuracy Zoom-in (Fusion Methods)', fontsize=14, fontweight='bold', pad=15)
ax2.set_xticks(xf)
ax2.set_xticklabels(fusion_stages, fontsize=9, fontweight='bold')
ax2.legend(fontsize=10, loc='upper right')
ax2.set_ylim(0, 2.0)

# Add exact value labels on top of zoomed bars
for rect in rects_f1 + rects_f2 + rects_f3:
    height = rect.get_height()
    ax2.annotate(f'{height:.3f}m',
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
output_file = "results/fusion_performance_comparison.png"
plt.savefig(output_file, dpi=300)
print(f"Chart successfully saved to {output_file}")
