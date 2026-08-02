"""
plot_10km_combined_comparison.py

Generates a 2-panel bar chart comparing Round 1 vs Round 2 post-fix metrics
side by side for each stream comparison.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

r1 = pd.read_csv('10 KM/Round 1/10km_round1_evaluation_summary.csv').set_index('Comparison')
r2 = pd.read_csv('10 KM/Round 2/10km_round2_evaluation_summary.csv').set_index('Comparison')

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.edgecolor': '#2d2d2d',
    'axes.linewidth': 1.1,
    'figure.facecolor': '#0f1117',
    'axes.facecolor': '#1a1d27',
    'text.color': '#e0e0e0',
    'axes.labelcolor': '#e0e0e0',
    'xtick.color': '#c0c0c0',
    'ytick.color': '#c0c0c0',
    'grid.color': '#333344',
})

fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=150)
fig.suptitle('10 KM Drives — Post-Fix Evaluation (Stream Consistency Metrics)\n'
             '⚠  No ground truth — these are stream agreement metrics, not accuracy',
             fontsize=14, fontweight='bold', color='#f0f0f0', y=0.98)

# --- Color scheme ---
C_H  = '#4fc3f7'   # Horizontal — light blue
C_V  = '#81c784'   # Vertical — green
C_3D = '#ef9a9a'   # 3D — soft red

C_R1 = '#7986cb'   # Round 1 fill
C_R2 = '#ffb74d'   # Round 2 fill

width = 0.32

# =========================================================
# Panel A: SPP-referenced displacements (left column)
# =========================================================
for col_idx, (metric_col, metric_label, color) in enumerate([
    ('H_RMS_m', 'Horizontal RMS (m)', C_H),
    ('V_RMS_m', 'Vertical RMS (m)',   C_V),
]):
    ax = axes[col_idx][0]

    panel_comparisons = [
        ('SPP vs PPP-B2b',          'PPP-B2b'),
        ('SPP vs L5',               'L5'),
        ('SPP vs Stage 1 Baseline', 'Stage 1'),
        ('SPP vs Stage 2 ML Corrected', 'Stage 2 ML'),
    ]

    labels  = [item[1] for item in panel_comparisons]
    vals_r1 = [r1.loc[item[0], metric_col] for item in panel_comparisons]
    vals_r2 = [r2.loc[item[0], metric_col] for item in panel_comparisons]

    x = np.arange(len(labels))
    b1 = ax.bar(x - width/2, vals_r1, width, label='Round 1', color=C_R1, edgecolor='#aaa', linewidth=0.7, alpha=0.92)
    b2 = ax.bar(x + width/2, vals_r2, width, label='Round 2', color=C_R2, edgecolor='#aaa', linewidth=0.7, alpha=0.92)

    ax.set_title(f'vs SPP Reference — {metric_label}', fontsize=11, fontweight='bold', pad=10, color='#e0e0e0')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(metric_label, fontsize=10, labelpad=6)
    ax.set_ylim(0, max(max(vals_r1), max(vals_r2)) * 1.28)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.2)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f'{h:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#e0e0e0')

# =========================================================
# Panel B: Precision & ML residual comparisons (right column)
# =========================================================
for col_idx, (metric_col, metric_label) in enumerate([
    ('H_RMS_m', 'Horizontal RMS (m)'),
    ('V_RMS_m', 'Vertical RMS (m)'),
]):
    ax = axes[col_idx][1]

    panel_comparisons = [
        ('PPP-B2b vs L5',              'B2b vs L5\n(Consistency)'),
        ('Stage 1 Baseline vs Stage 2 ML', 'Stage1→ML\n(Correction)'),
        ('L5 vs Stage 2 ML',           'L5 vs ML\n(Agreement)'),
        ('PPP-B2b vs Stage 2 ML',      'B2b vs ML\n(Agreement)'),
    ]

    labels  = [item[1] for item in panel_comparisons]
    vals_r1 = [r1.loc[item[0], metric_col] for item in panel_comparisons]
    vals_r2 = [r2.loc[item[0], metric_col] for item in panel_comparisons]

    x = np.arange(len(labels))
    b1 = ax.bar(x - width/2, vals_r1, width, label='Round 1', color=C_R1, edgecolor='#aaa', linewidth=0.7, alpha=0.92)
    b2 = ax.bar(x + width/2, vals_r2, width, label='Round 2', color=C_R2, edgecolor='#aaa', linewidth=0.7, alpha=0.92)

    ax.set_title(f'Precision & ML Residuals — {metric_label}', fontsize=11, fontweight='bold', pad=10, color='#e0e0e0')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel(metric_label, fontsize=10, labelpad=6)
    ax.set_ylim(0, max(max(vals_r1), max(vals_r2)) * 1.28)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, framealpha=0.2)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f'{h:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords='offset points',
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#e0e0e0')

plt.tight_layout(rect=[0, 0, 1, 0.96])

out_path = Path('results/10km_both_rounds_combined_comparison.png')
out_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print(f'Saved -> {out_path}')
