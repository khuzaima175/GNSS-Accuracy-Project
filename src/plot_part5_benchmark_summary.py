"""
plot_part5_benchmark_summary.py

Generates a clear, publication-grade benchmark summary visualization matching
Part 5 (Final Accuracy Metrics & Benchmark Summary) of the GNSS Fusion Report.
Directly compares Raw SPP, Best Single Stream (L5), Stage 1 Physics, Stage 2 ML Vertical,
and the Final Hybrid Model across Horizontal, Vertical, and 3D Vector RMS Errors.
"""

import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("results", exist_ok=True)

methods = [
    "Raw SPP\n(Standard GPS)",
    "Best Single Stream\n(L5 Dual-Freq)",
    "Stage 1\n(Physics Fused)",
    "Stage 2\n(ML Vertical)",
    "Final Hybrid Model\n(Production Ready)"
]

horiz_rms = [10.890, 0.920, 0.850, 1.007, 0.850]
vert_rms  = [8.450,  1.450, 1.029, 0.641, 0.641]
vector_3d = [13.780, 1.710, 1.465, 1.194, 1.180]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.5), dpi=300, gridspec_kw={'width_ratios': [1, 1.3]})

x = np.arange(len(methods))
width = 0.25

# -----------------------------------------------------------------------------
# Subplot 1: Complete Benchmark (Including SPP baseline)
# -----------------------------------------------------------------------------
rects1_1 = ax1.bar(x - width, horiz_rms, width, label='Horizontal RMS (m)', color='#2980b9')
rects1_2 = ax1.bar(x, vert_rms, width, label='Vertical RMS (m)', color='#8e44ad')
rects1_3 = ax1.bar(x + width, vector_3d, width, label='3D Vector RMS (m)', color='#27ae60')

ax1.set_ylabel('Position Error (Meters)', fontsize=12, fontweight='bold')
ax1.set_title('Complete Benchmark Overview (All Methods)', fontsize=13, fontweight='bold', pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=8.5, fontweight='bold')
ax1.legend(fontsize=9, loc='upper right')
ax1.set_ylim(0, 16)
ax1.grid(axis='y', linestyle='--', alpha=0.5)

for rect in rects1_1 + rects1_2 + rects1_3:
    h = rect.get_height()
    ax1.annotate(f'{h:.2f}m',
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=7.5, rotation=35)

# Annotate Overall 91.4% Reduction
ax1.annotate('91.4% Overall Error\nReduction vs SPP!',
            xy=(4 + width, 1.180), xytext=(3.2, 8.5),
            arrowprops=dict(facecolor='#27ae60', shrink=0.08, width=2, headwidth=8),
            fontsize=10, fontweight='bold', color='#1e8449',
            bbox=dict(boxstyle="round,pad=0.4", fc="#eafaf1", ec="#27ae60", lw=1.5))

# -----------------------------------------------------------------------------
# Subplot 2: Sub-Meter High Precision Zoom-In (Precision Stream vs Fusion)
# -----------------------------------------------------------------------------
methods_sub = methods[1:]
horiz_sub   = horiz_rms[1:]
vert_sub    = vert_rms[1:]
vector_sub  = vector_3d[1:]

x_sub = np.arange(len(methods_sub))

rects2_1 = ax2.bar(x_sub - width, horiz_sub, width, label='Horizontal RMS (m)', color='#2980b9')
rects2_2 = ax2.bar(x_sub, vert_sub, width, label='Vertical RMS (m)', color='#8e44ad')
rects2_3 = ax2.bar(x_sub + width, vector_sub, width, label='3D Vector RMS (m)', color='#27ae60')

ax2.set_ylabel('Position Error (Meters)', fontsize=12, fontweight='bold')
ax2.set_title('Sub-Meter Precision Zoom-In (Part 5 Table)', fontsize=13, fontweight='bold', pad=15)
ax2.set_xticks(x_sub)
ax2.set_xticklabels(methods_sub, fontsize=9, fontweight='bold')
ax2.legend(fontsize=9.5, loc='upper right')
ax2.set_ylim(0, 2.0)
ax2.grid(axis='y', linestyle='--', alpha=0.5)

for rect in rects2_1 + rects2_2 + rects2_3:
    h = rect.get_height()
    ax2.annotate(f'{h:.3f}m',
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=8, fontweight='bold')

# Callout for Final Hybrid vs Best Single Stream L5
ax2.annotate('3D Vector: 1.180m\n(31% better than L5 1.710m)',
            xy=(3 + width, 1.180), xytext=(2.1, 1.65),
            arrowprops=dict(facecolor='#27ae60', shrink=0.08, width=1.5, headwidth=6),
            fontsize=9.5, fontweight='bold', color='#1e8449',
            bbox=dict(boxstyle="round,pad=0.4", fc="#eafaf1", ec="#27ae60", lw=1.2))

plt.tight_layout()
output_file = "results/part5_final_benchmark_summary.png"
plt.savefig(output_file, dpi=300)
print(f"Successfully generated {output_file}")
