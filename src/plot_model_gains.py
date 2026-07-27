"""
plot_model_gains.py

Produces a single multi-panel figure showing what the hybrid Stage 1+2
model gains over individual GNSS streams (SPP, B2B, L5) and the
classical weighted baseline. Designed for inclusion in a project report.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pyproj import Geod

GEOD = Geod(ellps="WGS84")

def hdist(lat1, lon1, lat2, lon2):
    _, _, d = GEOD.inv(lon1, lat1, lon2, lat2)
    return d

# ── Load all per-round error CSVs ────────────────────────────────────────────
rounds = {
    1: {
        "dir": "data/processed/Round1 1026-1035",
        "b2b":    "round1_b2b_error.csv",
        "l5":     "round1_l5_error.csv",
        "spp":    "round1_spp_error.csv",
        "hybrid": "round1_hybrid_error.csv",
    },
    2: {
        "dir": "data/processed/Round2 1049-1057",
        "b2b":    "round2_b2b_error.csv",
        "l5":     "round2_l5_error.csv",
        "spp":    "round2_spp_error.csv",
        "hybrid": "round2_hybrid_error.csv",
    },
    3: {
        "dir": "data/processed/Round3 1105-1111",
        "b2b":    "round3_b2b_error.csv",
        "l5":     "round3_l5_error.csv",
        "spp":    "round3_spp_error.csv",
        "hybrid": "round3_hybrid_error.csv",
    },
}

data = {}
for r, info in rounds.items():
    d = info["dir"]
    data[r] = {
        "b2b":    pd.read_csv(f"{d}/{info['b2b']}")["horizontal_error_m"].dropna().values,
        "l5":     pd.read_csv(f"{d}/{info['l5']}")["horizontal_error_m"].dropna().values,
        "spp":    pd.read_csv(f"{d}/{info['spp']}")["horizontal_error_m"].dropna().values,
        "hybrid_h": pd.read_csv(f"{d}/{info['hybrid']}")["hybrid_horizontal_error_m"].dropna().values,
        "hybrid_v": pd.read_csv(f"{d}/{info['hybrid']}")["hybrid_vertical_error_m"].dropna().values,
        "hybrid_3d": pd.read_csv(f"{d}/{info['hybrid']}")["hybrid_3d_error_m"].dropna().values,
        "b2b_v":  pd.read_csv(f"{d}/{info['b2b']}")["vertical_error_m"].dropna().values
                  if "vertical_error_m" in pd.read_csv(f"{d}/{info['b2b']}").columns else None,
        "l5_v":   pd.read_csv(f"{d}/{info['l5']}")["vertical_error_m"].dropna().values
                  if "vertical_error_m" in pd.read_csv(f"{d}/{info['l5']}").columns else None,
        "baseline_h": pd.read_csv(f"{d}/{info['hybrid']}")["weighted_horizontal_error_m"].dropna().values,
        "baseline_v": pd.read_csv(f"{d}/{info['hybrid']}")["weighted_vertical_error_m"].dropna().values,
        "ts": pd.read_csv(f"{d}/{info['hybrid']}", parse_dates=["timestamp_utc"])["timestamp_utc"],
    }

# Pooled
all_spp   = np.concatenate([data[r]["spp"]       for r in rounds])
all_b2b   = np.concatenate([data[r]["b2b"]       for r in rounds])
all_l5    = np.concatenate([data[r]["l5"]        for r in rounds])
all_base  = np.concatenate([data[r]["baseline_h"] for r in rounds])
all_hyb_h = np.concatenate([data[r]["hybrid_h"]  for r in rounds])
all_hyb_v = np.concatenate([data[r]["hybrid_v"]  for r in rounds])
all_hyb_3d= np.concatenate([data[r]["hybrid_3d"] for r in rounds])
all_base_v= np.concatenate([data[r]["baseline_v"] for r in rounds])

# ── Color palette ─────────────────────────────────────────────────────────────
C = {
    "spp":     "#e05252",
    "b2b":     "#f5a623",
    "l5":      "#4a90d9",
    "baseline":"#8e44ad",
    "hybrid":  "#27ae60",
    "bg":      "#0f1117",
    "panel":   "#1a1d27",
    "text":    "#e8eaf0",
    "grid":    "#2a2d3a",
}

plt.rcParams.update({
    "figure.facecolor":  C["bg"],
    "axes.facecolor":    C["panel"],
    "axes.edgecolor":    C["grid"],
    "axes.labelcolor":   C["text"],
    "xtick.color":       C["text"],
    "ytick.color":       C["text"],
    "text.color":        C["text"],
    "grid.color":        C["grid"],
    "grid.linewidth":    0.6,
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.titleweight":  "bold",
})

fig = plt.figure(figsize=(18, 13))
fig.patch.set_facecolor(C["bg"])
gs = GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38,
              left=0.07, right=0.97, top=0.91, bottom=0.07)

LABELS  = ["SPP", "B2B", "L5", "Stage 1\nBaseline", "Hybrid\nStage 1+2"]
COLORS  = [C["spp"], C["b2b"], C["l5"], C["baseline"], C["hybrid"]]

# ── Panel A: Pooled horizontal mean/median/RMS bar chart ─────────────────────
ax_a = fig.add_subplot(gs[0, :2])
means   = [np.mean(all_spp), np.mean(all_b2b), np.mean(all_l5), np.mean(all_base), np.mean(all_hyb_h)]
medians = [np.median(all_spp), np.median(all_b2b), np.median(all_l5), np.median(all_base), np.median(all_hyb_h)]
rms     = [np.sqrt(np.mean(v**2)) for v in [all_spp, all_b2b, all_l5, all_base, all_hyb_h]]

x = np.arange(len(LABELS))
w = 0.25
bars_m = ax_a.bar(x - w, means,   w, label="Mean",   color=COLORS, alpha=0.95, zorder=3)
bars_d = ax_a.bar(x,     medians, w, label="Median", color=COLORS, alpha=0.65, zorder=3, hatch="//")
bars_r = ax_a.bar(x + w, rms,     w, label="RMS",    color=COLORS, alpha=0.40, zorder=3, hatch="xx")

ax_a.set_xticks(x); ax_a.set_xticklabels(LABELS, fontsize=10)
ax_a.set_ylabel("Horizontal Error (m)"); ax_a.set_title("A  Pooled Horizontal Accuracy — All 3 Rounds")
ax_a.set_ylim(0, max(means) * 1.18)
ax_a.axhline(means[4], color=C["hybrid"], lw=1.2, ls="--", alpha=0.7)
ax_a.grid(axis="y", zorder=0)
# value labels on mean bars
for bar, v in zip(bars_m, means):
    ax_a.text(bar.get_x() + bar.get_width()/2, v + 0.04, f"{v:.2f}",
              ha="center", va="bottom", fontsize=8, color=C["text"])

legend_handles = [
    mpatches.Patch(facecolor="white", alpha=0.90, label="Mean"),
    mpatches.Patch(facecolor="white", alpha=0.60, hatch="//", label="Median"),
    mpatches.Patch(facecolor="white", alpha=0.35, hatch="xx", label="RMS"),
]
ax_a.legend(handles=legend_handles, loc="upper right", fontsize=9,
            facecolor=C["panel"], edgecolor=C["grid"])

# ── Panel B: Per-round horizontal mean comparison ─────────────────────────────
ax_b = fig.add_subplot(gs[0, 2])
r_labels = ["R1", "R2", "R3"]
h_b2b  = [data[r]["b2b"].mean()  for r in [1,2,3]]
h_l5   = [data[r]["l5"].mean()   for r in [1,2,3]]
h_hyb  = [data[r]["hybrid_h"].mean() for r in [1,2,3]]
xi = np.arange(3)
ax_b.bar(xi - 0.22, h_b2b,  0.22, color=C["b2b"],    alpha=0.85, label="B2B",    zorder=3)
ax_b.bar(xi,        h_l5,   0.22, color=C["l5"],     alpha=0.85, label="L5",     zorder=3)
ax_b.bar(xi + 0.22, h_hyb,  0.22, color=C["hybrid"], alpha=0.95, label="Hybrid", zorder=3)
ax_b.set_xticks(xi); ax_b.set_xticklabels(r_labels)
ax_b.set_ylabel("Mean Horiz. Error (m)"); ax_b.set_title("B  Per-Round Horizontal")
ax_b.legend(fontsize=8, facecolor=C["panel"], edgecolor=C["grid"])
ax_b.grid(axis="y", zorder=0)

# ── Panel C: CDF — pooled horizontal error ────────────────────────────────────
ax_c = fig.add_subplot(gs[1, :2])
for arr, label, color in [
    (all_spp,    "SPP",             C["spp"]),
    (all_b2b,    "B2B",             C["b2b"]),
    (all_l5,     "L5",              C["l5"]),
    (all_base,   "Stage 1 Baseline",C["baseline"]),
    (all_hyb_h,  "Hybrid Stage1+2", C["hybrid"]),
]:
    sorted_e = np.sort(arr)
    cdf = np.arange(1, len(sorted_e)+1) / len(sorted_e)
    ax_c.plot(sorted_e, cdf, color=color, lw=2.0 if label.startswith("Hybrid") else 1.4,
              ls="-" if label.startswith("Hybrid") else "--",
              label=label, alpha=0.95 if label.startswith("Hybrid") else 0.75)

ax_c.axvline(1.0, color=C["text"], lw=0.8, ls=":", alpha=0.4)
ax_c.text(1.02, 0.05, "1 m", color=C["text"], fontsize=8, alpha=0.6)
ax_c.set_xlim(0, 8); ax_c.set_ylim(0, 1)
ax_c.set_xlabel("Horizontal Error (m)"); ax_c.set_ylabel("Cumulative Fraction")
ax_c.set_title("C  CDF of Horizontal Error — Pooled (All Rounds)")
ax_c.legend(fontsize=9, facecolor=C["panel"], edgecolor=C["grid"])
ax_c.grid(zorder=0)

# ── Panel D: Vertical improvement ─────────────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 2])
v_base  = [data[r]["baseline_v"].mean() for r in [1,2,3]]
v_hyb   = [data[r]["hybrid_v"].mean()   for r in [1,2,3]]
xi = np.arange(3)
ax_d.bar(xi - 0.18, v_base, 0.35, color=C["baseline"], alpha=0.80, label="Stage 1 Baseline", zorder=3)
ax_d.bar(xi + 0.18, v_hyb,  0.35, color=C["hybrid"],   alpha=0.95, label="Hybrid Stage1+2",  zorder=3)
# improvement % annotation
for i, (b, h) in enumerate(zip(v_base, v_hyb)):
    pct = 100*(1 - h/b)
    ax_d.text(i, max(b,h)+0.05, f"{pct:+.0f}%", ha="center", fontsize=9,
              color=C["hybrid"] if pct > 0 else C["spp"], fontweight="bold")
ax_d.set_xticks(xi); ax_d.set_xticklabels(r_labels)
ax_d.set_ylabel("Mean Vertical Error (m)"); ax_d.set_title("D  Vertical Accuracy Gain")
ax_d.legend(fontsize=8, facecolor=C["panel"], edgecolor=C["grid"])
ax_d.grid(axis="y", zorder=0)

# ── Panel E: Time-series horizontal error for each round ─────────────────────
ax_e1 = fig.add_subplot(gs[2, 0])
ax_e2 = fig.add_subplot(gs[2, 1])
ax_e3 = fig.add_subplot(gs[2, 2])
axs_e = [ax_e1, ax_e2, ax_e3]

for ax, r in zip(axs_e, [1,2,3]):
    ts = data[r]["ts"].reset_index(drop=True)
    elapsed = (ts - ts.iloc[0]).dt.total_seconds()

    n = min(len(elapsed), len(data[r]["b2b"]), len(data[r]["l5"]), len(data[r]["hybrid_h"]))
    el = elapsed.values[:n]
    ax.plot(el, data[r]["b2b"][:n],     color=C["b2b"],     lw=1.0, alpha=0.65, label="B2B")
    ax.plot(el, data[r]["l5"][:n],      color=C["l5"],      lw=1.0, alpha=0.65, label="L5")
    ax.plot(el, data[r]["baseline_h"][:n], color=C["baseline"], lw=1.2, alpha=0.75, ls="--", label="Baseline")
    ax.plot(el, data[r]["hybrid_h"][:n], color=C["hybrid"],  lw=1.6, alpha=0.95, label="Hybrid")
    ax.set_xlabel("Elapsed (s)"); ax.set_ylabel("Horiz. Error (m)" if r==1 else "")
    ax.set_title(f"E{r}  Round {r} — Error Over Time")
    ax.set_ylim(bottom=0)
    ax.grid(zorder=0)
    if r == 1:
        ax.legend(fontsize=8, facecolor=C["panel"], edgecolor=C["grid"])

# ── Main title & summary annotation ──────────────────────────────────────────
improvement_h  = 100*(1 - all_hyb_h.mean()  / all_l5.mean())
improvement_v  = 100*(1 - all_hyb_v.mean()  / all_base_v.mean())

fig.suptitle(
    f"GNSS Fusion Model — Performance Gains over Individual Streams\n"
    f"Hybrid horizontal: {all_hyb_h.mean():.3f} m mean  "
    f"({improvement_h:+.1f}% vs L5)   │   "
    f"Hybrid vertical: {all_hyb_v.mean():.3f} m mean  "
    f"({improvement_v:+.1f}% vs Stage 1 baseline)   │   "
    f"Combined 3D: {all_hyb_3d.mean():.3f} m mean",
    fontsize=12, fontweight="bold", color=C["text"], y=0.97
)

out = "results/model_gains.png"
import os; os.makedirs("results", exist_ok=True)
fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=C["bg"])
print(f"Saved -> {out}")
