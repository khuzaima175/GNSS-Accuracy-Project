"""
generate_summary_plots.py

Reads all round*_source_error.csv files from data/processed/RoundN .../
and produces four outputs in results/:
  1. mean_error_by_round_source.png   -- grouped bar chart (linear scale)
  2. mean_error_log_scale.png         -- same but log-scale y-axis
  3. error_distribution_boxplot.png   -- box plots of full error distributions
  4. summary_table.csv                -- numeric summary table

Usage:
    python src/generate_summary_plots.py data/processed results
"""

import sys
import os
import glob
import re
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── colour palette ──────────────────────────────────────────────────────────
COLOURS = {
    "spp": "#e05252",   # warm red
    "b2b": "#4a90d9",   # blue
    "l5":  "#4caf7d",   # green
}
LABELS = {"spp": "SPP (Basic)", "b2b": "B2B (PPP-B2b)", "l5": "L5 (Dual-freq)"}
SOURCES = ["spp", "b2b", "l5"]
ROUNDS  = [1, 2, 3]

# ── matplotlib style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "font.size":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":    True,
    "grid.alpha":   0.35,
    "grid.linestyle": "--",
    "figure.dpi":   150,
})


# ── helpers ──────────────────────────────────────────────────────────────────
def find_error_file(processed_root: Path, round_n: int, source: str):
    """Return path to roundN_source_error.csv, searching recursively."""
    pattern = str(processed_root / f"**" / f"round{round_n}_{source}_error.csv")
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        # also check the old plain name (round1_error.csv → spp)
        if source == "spp":
            fallback = str(processed_root / f"**" / f"round{round_n}_error.csv")
            hits = glob.glob(fallback, recursive=True)
    return Path(hits[0]) if hits else None


def load_all(processed_root: Path):
    """
    Returns:
        stats  – DataFrame indexed by (round, source) with error statistics
        series – dict {(round, source): Series of horizontal_error_m values}
    """
    rows   = []
    series = {}
    for r in ROUNDS:
        for s in SOURCES:
            fp = find_error_file(processed_root, r, s)
            if fp is None:
                print(f"  [WARN] Not found: round{r}_{s}_error.csv — skipped")
                continue
            df  = pd.read_csv(fp)
            col = "horizontal_error_m"
            if col not in df.columns:
                print(f"  [WARN] {fp.name}: missing column '{col}' — skipped")
                continue
            err = df[col].dropna()
            series[(r, s)] = err
            rows.append({
                "round":  r,
                "source": s,
                "n":      len(err),
                "mean":   err.mean(),
                "median": err.median(),
                "std":    err.std(),
                "min":    err.min(),
                "max":    err.max(),
                "p95":    err.quantile(0.95),
            })
    stats = pd.DataFrame(rows).set_index(["round", "source"])
    return stats, series


# ── Plot 1 & 2: grouped bar charts ───────────────────────────────────────────
def plot_grouped_bars(stats, out_dir: Path, log_scale=False):
    fig, ax = plt.subplots(figsize=(9, 5))

    n_rounds  = len(ROUNDS)
    n_sources = len(SOURCES)
    width     = 0.22
    gap       = 0.08
    group_w   = n_sources * width + gap

    x_centers = np.arange(n_rounds) * (group_w + 0.3)

    for si, src in enumerate(SOURCES):
        for ri, r in enumerate(ROUNDS):
            if (r, src) not in stats.index:
                continue
            row = stats.loc[(r, src)]
            x = x_centers[ri] + si * width - (n_sources - 1) * width / 2
            h = row["mean"]
            p = row["p95"]

            # Draw bar
            ax.bar(
                x, h, width=width,
                color=COLOURS[src], label=LABELS[src] if ri == 0 else "",
                edgecolor="white", linewidth=0.5, zorder=3,
            )
            # 95th-percentile tick on top of bar
            ax.plot([x - width * 0.35, x + width * 0.35], [p, p],
                    color="black", linewidth=1.2, zorder=4)

            # Label on top of bar
            val_str = f"{h:.2f}"
            is_r3_b2b = (r == 3 and src == "b2b")
            if is_r3_b2b:
                val_str += "*"

            # Offset multiplier for text height
            y_pos = h * (1.08 if log_scale else 1.01)
            ax.text(
                x, y_pos, val_str,
                ha="center", va="bottom", fontsize=8,
                color="red" if is_r3_b2b else "#333333",
                fontweight="bold" if is_r3_b2b else "normal"
            )

    ax.set_xticks(x_centers)
    ax.set_xticklabels([f"Round {r}" for r in ROUNDS])
    ax.set_ylabel("Horizontal position error (m)")
    ax.set_xlabel("")
    title = "Mean Horizontal Position Error by Round & Configuration"
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        title += "  [log scale]"
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper right", framealpha=0.9)

    # Note at the bottom
    note_text = "— top tick = 95th percentile\n* R3 B2B captured during PPP convergence phase (short run duration)"
    ax.text(0.98, 0.02, note_text,
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#555555", style="italic")

    fig.tight_layout()
    suffix = "_log_scale" if log_scale else "_by_round_source"
    fname  = f"mean_error{suffix}.png"
    fig.savefig(out_dir / fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


# ── Plot 3: box plots ─────────────────────────────────────────────────────────
def plot_boxplots(series, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=False)

    for ri, r in enumerate(ROUNDS):
        ax = axes[ri]
        data   = []
        labels = []
        cols   = []
        for src in SOURCES:
            key = (r, src)
            if key not in series:
                continue
            data.append(series[key].values)
            labels.append(LABELS[src])
            cols.append(COLOURS[src])

        bp = ax.boxplot(
            data,
            patch_artist=True,
            notch=False,
            widths=0.45,
            medianprops=dict(color="white", linewidth=2),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
            flierprops=dict(marker="o", markersize=3, alpha=0.4),
        )
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.82)
        for flier, col in zip(bp["fliers"], cols):
            flier.set_markerfacecolor(col)

        ax.set_title(f"Round {r}", fontweight="bold")
        ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=9)
        ax.set_ylabel("Horizontal error (m)" if ri == 0 else "")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(6))

    fig.suptitle(
        "Full Error Distribution by Round & Configuration",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fname = "error_distribution_boxplot.png"
    fig.savefig(out_dir / fname, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) not in (2, 3):
        print("Usage: python generate_summary_plots.py <processed_root> [results_dir]")
        sys.exit(1)

    processed_root = Path(sys.argv[1])
    out_dir        = Path(sys.argv[2]) if len(sys.argv) == 3 else Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading error files from: {processed_root}")
    stats, series = load_all(processed_root)

    if stats.empty:
        print("No error files found. Check your paths and filenames.")
        sys.exit(1)

    print(f"\nLoaded data for: {sorted(series.keys())}")
    print("\nGenerating plots …")

    plot_grouped_bars(stats, out_dir, log_scale=False)
    plot_grouped_bars(stats, out_dir, log_scale=True)
    plot_boxplots(series, out_dir)

    # ── summary CSV ──────────────────────────────────────────────────────────
    csv_path = out_dir / "summary_table.csv"
    stats.reset_index().rename(columns={
        "round": "Round", "source": "Configuration",
        "n": "Matched Points", "mean": "Mean Error (m)",
        "median": "Median Error (m)", "std": "Std Dev (m)",
        "min": "Min Error (m)", "max": "Max Error (m)",
        "p95": "95th Percentile (m)",
    }).to_csv(csv_path, index=False, float_format="%.4f")
    print(f"  Saved summary_table.csv")

    print(f"\nAll outputs written to: {out_dir.resolve()}")
    print("\n-- Summary Table ---------------------------------------------")
    print(stats.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
