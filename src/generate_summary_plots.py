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
    # Wider figure + extra bottom margin for footnote
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.subplots_adjust(bottom=0.15, top=0.91)

    n_sources = len(SOURCES)
    width     = 0.22          # bar width
    group_gap = 0.55          # gap between round-groups
    group_w   = n_sources * width

    x_centers = np.arange(len(ROUNDS)) * (group_w + group_gap)

    # ── draw bars ────────────────────────────────────────────────────────────
    for si, src in enumerate(SOURCES):
        for ri, r in enumerate(ROUNDS):
            if (r, src) not in stats.index:
                continue
            row = stats.loc[(r, src)]
            x   = x_centers[ri] + si * width - (n_sources - 1) * width / 2
            h   = row["mean"]

            ax.bar(
                x, h, width=width * 0.88,
                color=COLOURS[src],
                label=LABELS[src] if ri == 0 else "",
                edgecolor="white", linewidth=0.6, zorder=3,
            )

            # ── value label above bar ────────────────────────────────────────
            is_r3_b2b = (r == 3 and src == "b2b")
            val_str   = f"{h:.2f}" + ("*" if is_r3_b2b else "")

            if log_scale:
                # place label a fixed 15 % above the bar top on log scale
                y_label = h * 1.18
            else:
                # linear: 2 % of the current y-range above the bar
                y_label = h + ax.get_ylim()[1] * 0.018 if ax.get_ylim()[1] > 0 else h * 1.04
                y_label = h * 1.03           # simpler: 3 % above

            ax.text(
                x, y_label, val_str,
                ha="center", va="bottom",
                fontsize=8.5,
                color="#c0392b" if is_r3_b2b else "#222222",
                fontweight="bold" if is_r3_b2b else "normal",
                zorder=5,
            )

    # ── axes cosmetics ───────────────────────────────────────────────────────
    ax.set_xticks(x_centers)
    ax.set_xticklabels([f"Round {r}" for r in ROUNDS], fontsize=11)
    ax.set_ylabel("Horizontal position error (m)", fontsize=10)

    title = "Mean Horizontal Position Error by Round & Configuration"
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        # bump y-limit up so labels clear the top
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 2.2)
        title += "  [log scale]"
    else:
        # add 20 % headroom above tallest bar so labels don't clip
        ax.set_ylim(0, ax.get_ylim()[1] * 1.20)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    # ── legend: inside axes, upper-right (always empty space above bars) ──────
    ax.legend(
        loc="upper right",
        framealpha=0.95,
        fontsize=10,
        edgecolor="#cccccc",
    )

    # ── footnote: placed in figure margin BELOW axes ─────────────────────────
    fig.text(
        0.5, 0.04,
        "* R3 B2B captured during PPP convergence phase (short session — filter not yet converged)",
        ha="center", va="bottom",
        fontsize=8.5, color="#555555", style="italic",
    )

    suffix = "_log_scale" if log_scale else "_by_round_source"
    fname  = f"mean_error{suffix}.png"
    fig.savefig(out_dir / fname, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved {fname}")


# ── Plot 3: box plots ─────────────────────────────────────────────────────────
def plot_boxplots(series, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), sharey=False)
    fig.subplots_adjust(bottom=0.20, top=0.88, wspace=0.38)

    short_labels = {
        "SPP (Basic)":    "SPP",
        "B2B (PPP-B2b)":  "B2B",
        "L5 (Dual-freq)": "L5",
    }

    for ri, r in enumerate(ROUNDS):
        ax = axes[ri]
        data, labels, cols = [], [], []
        for src in SOURCES:
            key = (r, src)
            if key in series:
                data.append(series[key].values)
                labels.append(LABELS[src])
                cols.append(COLOURS[src])

        # ── draw box plot ─────────────────────────────────────────────────────
        bp = ax.boxplot(
            data,
            patch_artist=True,
            notch=False,
            widths=0.48,
            medianprops=dict(color="white", linewidth=2.5, zorder=5),
            whiskerprops=dict(linewidth=1.4, linestyle="--", color="#555555"),
            capprops=dict(linewidth=2.0, color="#333333"),
            flierprops=dict(marker="o", markersize=3.5, alpha=0.40,
                            linestyle="none"),
            zorder=3,
        )
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
        for flier, col in zip(bp["fliers"], cols):
            flier.set_markerfacecolor(col)
            flier.set_markeredgecolor(col)

        # ── log y-scale: SPP (~10 m) and B2B/L5 (~0.5 m) co-visible ─────────
        all_vals = np.concatenate([d[d > 0] for d in data])
        ymin_data = float(np.min(all_vals)) * 0.6   # 40% below smallest point
        ax.set_yscale("log")
        ax.set_ylim(bottom=ymin_data)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if v >= 0.01 else ""
        ))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.tick_params(axis="y", which="minor", length=0)

        # ── median badge: above upper whisker cap, coloured border ────────────
        # bp["caps"] stores (lower_cap, upper_cap) pairs → every odd index
        for i, d in enumerate(data):
            med       = float(np.median(d))
            upper_cap = float(bp["caps"][2 * i + 1].get_ydata()[0])
            y_text    = upper_cap * 1.30          # 30 % above cap in log space
            ax.text(
                i + 1, y_text,
                f"med: {med:.2f} m",
                ha="center", va="bottom",
                fontsize=8.5, fontweight="bold",
                color=cols[i], zorder=6,
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="white",
                          edgecolor=cols[i],
                          linewidth=0.9,
                          alpha=0.92),
            )

        # ── give enough headroom so the topmost badge isn't clipped ──────────
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo, yhi * 2.8)

        # ── x-axis: short, colour-coded labels ───────────────────────────────
        ax.set_title(f"Round {r}", fontweight="bold", fontsize=12, pad=8)
        ax.set_xticks(range(1, len(data) + 1))
        ax.set_xticklabels(
            [short_labels.get(lbl, lbl) for lbl in labels],
            fontsize=11,
        )
        for tick, col in zip(ax.get_xticklabels(), cols):
            tick.set_color(col)
            tick.set_fontweight("bold")

        ax.set_ylabel(
            "Horizontal error (m) — log scale" if ri == 0 else "",
            fontsize=10,
        )
        ax.set_xlim(0.4, len(data) + 0.6)

    fig.suptitle(
        "Full Error Distribution by Round & Configuration",
        fontsize=13, fontweight="bold",
    )

    # Shared colour legend at figure bottom
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=COLOURS[s], label=LABELS[s]) for s in SOURCES]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.01),
        framealpha=0.95,
        fontsize=10,
        edgecolor="#cccccc",
    )

    fname = "error_distribution_boxplot.png"
    fig.savefig(out_dir / fname, bbox_inches="tight", dpi=150)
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
