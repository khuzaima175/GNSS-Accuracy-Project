"""
generate_summary_plots.py

Reads all round*_source_error.csv files from data/processed/RoundN .../
and produces outputs in results/ for both Horizontal and Vertical errors:
  1. mean_horizontal_error_by_round_source.png   -- grouped bar chart (linear scale)
  2. mean_horizontal_error_log_scale.png         -- same but log-scale y-axis
  3. horizontal_error_distribution_boxplot.png   -- box plots of full error distributions
  4. mean_vertical_error_by_round_source.png     -- grouped bar chart (linear scale)
  5. mean_vertical_error_log_scale.png           -- same but log-scale y-axis
  6. vertical_error_distribution_boxplot.png     -- box plots of full error distributions
  7. summary_table.csv                           -- numeric summary table (both H & V and 3D)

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
        stats    – DataFrame indexed by (round, source) with error statistics
        series_h – dict {(round, source): Series of horizontal_error_m values}
        series_v – dict {(round, source): Series of vertical_error_abs_m values}
    """
    rows   = []
    series_h = {}
    series_v = {}
    for r in ROUNDS:
        for s in SOURCES:
            fp = find_error_file(processed_root, r, s)
            if fp is None:
                print(f"  [WARN] Not found: round{r}_{s}_error.csv — skipped")
                continue
            df  = pd.read_csv(fp)
            
            # Horizontal error
            col_h = "horizontal_error_m"
            if col_h not in df.columns:
                print(f"  [WARN] {fp.name}: missing column '{col_h}' — skipped")
                continue
            err_h = df[col_h].dropna()
            series_h[(r, s)] = err_h

            # Vertical error (absolute)
            col_v = "vertical_error_abs_m"
            err_v = df[col_v].dropna() if col_v in df.columns else pd.Series(dtype=float)
            if not err_v.empty:
                series_v[(r, s)] = err_v

            # 3D error
            col_3d = "error_3d_m"
            err_3d = df[col_3d].dropna() if col_3d in df.columns else pd.Series(dtype=float)

            stats_row = {
                "round":  r,
                "source": s,
                "n":      len(err_h),
                # Horizontal stats
                "h_mean":   err_h.mean(),
                "h_median": err_h.median(),
                "h_std":    err_h.std(),
                "h_min":    err_h.min(),
                "h_max":    err_h.max(),
                "h_p95":    err_h.quantile(0.95),
            }

            # Vertical stats (if present)
            if not err_v.empty:
                stats_row.update({
                    "v_mean":   err_v.mean(),
                    "v_median": err_v.median(),
                    "v_std":    err_v.std(),
                    "v_min":    err_v.min(),
                    "v_max":    err_v.max(),
                    "v_p95":    err_v.quantile(0.95),
                })
            else:
                stats_row.update({
                    "v_mean":   np.nan, "v_median": np.nan, "v_std": np.nan,
                    "v_min":    np.nan, "v_max":    np.nan, "v_p95": np.nan,
                })

            # 3D stats (if present)
            if not err_3d.empty:
                stats_row.update({
                    "d3_mean":   err_3d.mean(),
                    "d3_median": err_3d.median(),
                })
            else:
                stats_row.update({
                    "d3_mean":   np.nan,
                    "d3_median": np.nan,
                })

            rows.append(stats_row)

    stats = pd.DataFrame(rows).set_index(["round", "source"])
    return stats, series_h, series_v


# ── Plot 1, 2, 4, 5: grouped bar charts ──────────────────────────────────────
def plot_grouped_bars(stats, out_dir: Path, err_type="horizontal", log_scale=False, stat="mean"):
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
            
            col_key = f"{'h' if err_type == 'horizontal' else 'v'}_{stat}"
            h = row[col_key]
            if pd.isna(h):
                continue

            ax.bar(
                x, h, width=width * 0.88,
                color=COLOURS[src],
                label=LABELS[src] if ri == 0 else "",
                edgecolor="white", linewidth=0.6, zorder=3,
            )

            # ── value label above bar ────────────────────────────────────────
            # For median charts, no asterisk needed since median is robust to spikes
            is_r3_b2b = (r == 3 and src == "b2b" and stat == "mean")
            val_str   = f"{h:.2f}" + ("*" if is_r3_b2b else "")

            if log_scale:
                # place label a fixed 15 % above the bar top on log scale
                y_label = h * 1.18
            else:
                # linear: 3 % above
                y_label = h * 1.03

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
    
    stat_label = "Median" if stat == "median" else "Mean"

    if err_type == "horizontal":
        ax.set_ylabel(f"Horizontal position error (m)", fontsize=10)
        title = f"{stat_label} Horizontal Position Error by Round & Configuration"
    else:
        ax.set_ylabel(f"Vertical position error (m)", fontsize=10)
        title = f"{stat_label} Vertical Position Error by Round & Configuration"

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

    # ── footnote ──────────────────────────────────────────────────────────────
    if stat == "mean":
        footnote = "* R3 B2B captured during PPP convergence phase (short session — filter not yet converged)"
    else:
        footnote = "Median shown: robust to transient filter spikes (e.g. R3 B2B convergence glitches)"
    fig.text(
        0.5, 0.04, footnote,
        ha="center", va="bottom",
        fontsize=8.5, color="#555555", style="italic",
    )

    prefix = f"{stat}_{'horizontal' if err_type == 'horizontal' else 'vertical'}_error"
    suffix = "_log_scale" if log_scale else "_by_round_source"

    # Save with specific name
    fname = f"{prefix}{suffix}.png"
    fig.savefig(out_dir / fname, bbox_inches="tight", dpi=150)

    # Legacy aliases for mean horizontal (don't break old references)
    if err_type == "horizontal" and stat == "mean":
        fig.savefig(out_dir / f"mean_error{suffix}.png", bbox_inches="tight", dpi=150)

    plt.close(fig)
    print(f"  Saved {fname}")


# ── Plot 3 & 6: box plots ────────────────────────────────────────────────────
def plot_boxplots(series, out_dir: Path, err_type="horizontal"):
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
                # filter out NaNs or empty
                vals = series[key].dropna().values
                if len(vals) > 0:
                    data.append(vals)
                    labels.append(LABELS[src])
                    cols.append(COLOURS[src])

        if not data:
            continue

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

        # ── log y-scale: SPP and B2B/L5 co-visible ────────────────────────────
        all_vals = np.concatenate([d[d > 0] for d in data])
        if len(all_vals) > 0:
            ymin_data = float(np.min(all_vals)) * 0.6   # 40% below smallest point
            ax.set_yscale("log")
            ax.set_ylim(bottom=ymin_data)
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(
                lambda v, _: f"{v:g}" if v >= 0.01 else ""
            ))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            ax.tick_params(axis="y", which="minor", length=0)

        # ── median badge: above upper whisker cap, coloured border ────────────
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

        if err_type == "horizontal":
            ax.set_ylabel(
                "Horizontal error (m) — log scale" if ri == 0 else "",
                fontsize=10,
            )
        else:
            ax.set_ylabel(
                "Vertical error (m) — log scale" if ri == 0 else "",
                fontsize=10,
            )
        ax.set_xlim(0.4, len(data) + 0.6)

    title_suffix = "Horizontal" if err_type == "horizontal" else "Vertical"
    fig.suptitle(
        f"Full {title_suffix} Error Distribution by Round & Configuration",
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

    fname = f"{err_type}_error_distribution_boxplot.png"
    fig.savefig(out_dir / fname, bbox_inches="tight", dpi=150)
    
    # Also save to old horizontal name if applicable
    if err_type == "horizontal":
        old_fname = "error_distribution_boxplot.png"
        fig.savefig(out_dir / old_fname, bbox_inches="tight", dpi=150)
        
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
    stats, series_h, series_v = load_all(processed_root)

    if stats.empty:
        print("No error files found. Check your paths and filenames.")
        sys.exit(1)

    print(f"\nLoaded data for horizontal: {sorted(series_h.keys())}")
    print(f"Loaded data for vertical: {sorted(series_v.keys())}")
    print("\nGenerating plots …")

    # Grouped bars — mean
    plot_grouped_bars(stats, out_dir, err_type="horizontal", log_scale=False, stat="mean")
    plot_grouped_bars(stats, out_dir, err_type="horizontal", log_scale=True,  stat="mean")
    plot_grouped_bars(stats, out_dir, err_type="vertical",   log_scale=False, stat="mean")
    plot_grouped_bars(stats, out_dir, err_type="vertical",   log_scale=True,  stat="mean")

    # Grouped bars — median (robust to transient spikes)
    plot_grouped_bars(stats, out_dir, err_type="horizontal", log_scale=False, stat="median")
    plot_grouped_bars(stats, out_dir, err_type="vertical",   log_scale=False, stat="median")

    # Boxplots
    plot_boxplots(series_h, out_dir, err_type="horizontal")
    plot_boxplots(series_v, out_dir, err_type="vertical")

    # ── summary CSV ──────────────────────────────────────────────────────────
    csv_path = out_dir / "summary_table.csv"
    stats.reset_index().rename(columns={
        "round": "Round", "source": "Configuration",
        "n": "Matched Points",
        "h_mean": "Mean Horiz Error (m)",
        "h_median": "Median Horiz Error (m)",
        "h_std": "Std Dev Horiz Error (m)",
        "h_min": "Min Horiz Error (m)",
        "h_max": "Max Horiz Error (m)",
        "h_p95": "95th Percentile Horiz Error (m)",
        "v_mean": "Mean Vert Error (m)",
        "v_median": "Median Vert Error (m)",
        "v_std": "Std Dev Vert Error (m)",
        "v_min": "Min Vert Error (m)",
        "v_max": "Max Vert Error (m)",
        "v_p95": "95th Percentile Vert Error (m)",
        "d3_mean": "Mean 3D Error (m)",
        "d3_median": "Median 3D Error (m)",
    }).to_csv(csv_path, index=False, float_format="%.4f")
    print(f"  Saved summary_table.csv")

    print(f"\nAll outputs written to: {out_dir.resolve()}")
    print("\n-- Summary Table ---------------------------------------------")
    print(stats.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
