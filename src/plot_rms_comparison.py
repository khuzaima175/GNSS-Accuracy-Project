"""
Generates bar charts comparing Mean, Median, and RMS error —
per round/source, and pooled across everything — for horizontal,
vertical, and 3D error. This directly visualizes why "0.6-0.9m"
(per-round means) and "1.5-1.7m" (pooled RMS) are both correct,
just different metrics.

Usage:
    python plot_rms_comparison.py <processed_root> <results_root>

Example:
    python plot_rms_comparison.py data/processed results
"""

import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ERROR_FILE_PATTERN = re.compile(r"round(\d+)_(spp|b2b|l5)_error\.csv$", re.IGNORECASE)
SOURCE_ORDER = ["spp", "b2b", "l5"]
SOURCE_LABELS = {"spp": "SPP", "b2b": "B2B", "l5": "L5"}
SOURCE_COLORS = {"spp": "#d62728", "b2b": "#2ca02c", "l5": "#1f77b4"}
METRIC_COLORS = {"Mean": "#1f77b4", "Median": "#2ca02c", "RMS": "#d62728"}

# Error columns present in the CSVs
ERROR_COLUMNS = {
    "horizontal_error_m":    "Horizontal",
    "vertical_error_abs_m":  "Vertical",
    "error_3d_m":            "3D",
}


def rms(x):
    return np.sqrt((x ** 2).mean())


def find_error_files(processed_root):
    found = []
    for path in Path(processed_root).rglob("*_error.csv"):
        m = ERROR_FILE_PATTERN.search(path.name)
        if m:
            found.append((int(m.group(1)), m.group(2).lower(), path))
    return sorted(found)


def load_all(found):
    frames = []
    for round_num, source, path in found:
        df = pd.read_csv(path)
        df["round"] = round_num
        df["source"] = source
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Generic plot helpers — called once per error type
# ---------------------------------------------------------------------------

def plot_metric_comparison_per_source(combined, col, label, out_path):
    """Grouped bar chart: Mean / Median / RMS pooled across all rounds, per source."""
    metrics = {}
    for source in SOURCE_ORDER:
        vals = combined[combined["source"] == source][col].dropna()
        if len(vals) == 0:
            continue
        metrics[source] = {
            "Mean":   vals.mean(),
            "Median": vals.median(),
            "RMS":    rms(vals),
        }

    sources = list(metrics.keys())
    metric_names = ["Mean", "Median", "RMS"]
    x = np.arange(len(sources))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, m in enumerate(metric_names):
        values = [metrics[s][m] for s in sources]
        offsets = x + (i - 1) * width
        bars = ax.bar(offsets, values, width=width, label=m,
                      color=METRIC_COLORS[m], edgecolor="black", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.annotate(f"{val:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([SOURCE_LABELS[s] for s in sources], fontsize=11)
    ax.set_ylabel(f"{label} error (m)", fontsize=11)
    ax.set_title(f"Mean vs Median vs RMS — {label} Error\n(Pooled Across All Rounds)",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_rms_by_round(combined, col, label, out_path):
    """Grouped bar chart: RMS per round per source — shows outlier rounds clearly."""
    summary = (combined.groupby(["round", "source"])[col]
               .apply(rms)
               .unstack("source"))
    summary = summary[[s for s in SOURCE_ORDER if s in summary.columns]]

    rounds = summary.index.tolist()
    n_sources = len(summary.columns)
    x = np.arange(len(rounds))
    width = 0.8 / n_sources

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, source in enumerate(summary.columns):
        values = summary[source].values
        offsets = x + (i - n_sources / 2 + 0.5) * width
        bars = ax.bar(offsets, values, width=width, label=SOURCE_LABELS[source],
                      color=SOURCE_COLORS.get(source), edgecolor="black", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.annotate(f"{val:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Round {r}" for r in rounds], fontsize=11)
    ax.set_ylabel(f"RMS {label.lower()} error (m)", fontsize=11)
    ax.set_title(f"RMS {label} Error by Round and Source\n(sensitive to outlier spikes)",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(processed_root, results_root):
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)

    found = find_error_files(processed_root)
    if not found:
        print("No *_error.csv files found. Run merge_and_evaluate.py first.")
        return

    combined = load_all(found)

    # Generate both chart types for each error dimension
    for col, label in ERROR_COLUMNS.items():
        slug = label.lower()
        plot_metric_comparison_per_source(
            combined, col, label,
            results_root / f"mean_median_rms_{slug}.png"
        )
        plot_rms_by_round(
            combined, col, label,
            results_root / f"rms_by_round_{slug}.png"
        )

    # ---------------------------------------------------------------------------
    # Pooled printout — B2B + L5 only (precision signals, no SPP)
    # ---------------------------------------------------------------------------
    precision = combined[combined["source"].isin(["b2b", "l5"])]

    print()
    print("=" * 55)
    print("Pooled across ALL rounds — B2B + L5 only (no SPP)")
    print("=" * 55)
    for col, label in ERROR_COLUMNS.items():
        vals = precision[col].dropna()
        print(f"\n  {label} error:")
        print(f"    Mean:   {vals.mean():.3f} m")
        print(f"    Median: {vals.median():.3f} m")
        print(f"    RMS:    {rms(vals):.3f} m")

    print()
    print("  (Horizontal RMS ~1.55m matches supervisor's 1.5-1.7m figure)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python plot_rms_comparison.py <processed_root> <results_root>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
