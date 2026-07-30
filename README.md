# GNSS Position Accuracy Analysis

Final-year project benchmarking the positional accuracy of three GNSS correction
signals — **SPP (Basic)**, **PPP-B2b (B2B)**, and **Dual-frequency L5** — against
an RTK-fixed NRTK ground truth, collected with a NovAtel ProPak6 receiver over
three measurement rounds.

---

## Repository Layout

```
GNSS-Accuracy-Project/
├── data/
│   ├── raw/              # Original receiver logs (not in repo — see .gitignore)
│   │   ├── Round1 .../
│   │   │   ├── 1st_162_B2B/   # PPP-B2b signal logs  (.nmea / .sol)
│   │   │   ├── 1st_164_L5/    # Dual-freq L5 logs    (.sol)
│   │   │   ├── 1st_NRTK/      # RTK ground-truth      (.gps)
│   │   │   └── 1st_SPP/       # Basic SPP logs        (extensionless)
│   │   ├── Round2 .../
│   │   └── Round3 .../
│   └── processed/        # Auto-generated clean CSVs (git-ignored)
├── results/              # Output plots and summary CSV
├── src/
│   ├── parse_gnss_log.py          # Core parser — NMEA/BESTXYZA/GPGGA → CSV
│   ├── batch_parse.py             # Step 1 — batch-parse raw/ → processed/
│   ├── merge_and_evaluate.py      # Core evaluator — time-align & compute error
│   ├── batch_evaluate.py          # Step 2 — batch-evaluate processed/ → error CSVs
│   ├── generate_summary_plots.py  # Step 3a — bar charts & boxplots
│   └── plot_rms_comparison.py     # Step 3b — Mean / Median / RMS comparison charts
├── requirements.txt
└── README.md
```

---

## Pipeline

Run the three steps in order from the project root:

### Step 1 — Parse raw logs

```bash
python src/batch_parse.py data/raw data/processed
```

Walks every file under `data/raw/`, detects the log format (NMEA `$GPGGA`,
NovAtel `BESTXYZA`, or plain GPS solution), and writes a clean CSV to a mirrored
path under `data/processed/`. Files that are binary or unrecognised are skipped
with a warning.

**Output columns:** `timestamp_utc, lat, lon, height, fix_quality, …`

### Step 2 — Evaluate accuracy

```bash
python src/batch_evaluate.py
```

For each round (1–3) and each signal source (SPP, B2B, L5), time-aligns the
parsed CSV against the NRTK ground-truth CSV (nearest-neighbour within 1 s) and
computes per-epoch errors. Drops ground-truth epochs where RTK fix was lost
(`fix_quality != 4`).

**Output per round:**
- `data/processed/RoundN .../roundN_spp_error.csv`
- `data/processed/RoundN .../roundN_b2b_error.csv`
- `data/processed/RoundN .../roundN_l5_error.csv`

**Error columns:** `horizontal_error_m, vertical_error_m, vertical_error_abs_m, error_3d_m`

### Step 3 — Generate plots

```bash
# Summary bar charts and boxplots
python src/generate_summary_plots.py data/processed results

# Mean / Median / RMS comparison charts
python src/plot_rms_comparison.py data/processed results
```

Writes all figures and a `summary_table.csv` to `results/`.

---

## Script Reference

| Script | Purpose |
|---|---|
| `parse_gnss_log.py` | Low-level parser called by `batch_parse`. Handles NMEA `$GPGGA`, NovAtel `BESTXYZA`, and plain `.sol` / `.gps` formats. |
| `batch_parse.py` | **Step 1.** Recursively parses every raw log in `data/raw/` into a clean CSV under `data/processed/`. |
| `merge_and_evaluate.py` | Core evaluator. Time-aligns one raw CSV against one ground-truth CSV and computes horizontal, vertical, and 3D error. Can be called standalone. |
| `batch_evaluate.py` | **Step 2.** Orchestrates `merge_and_evaluate` across all rounds and sources. Produces `roundN_source_error.csv` files. |
| `generate_summary_plots.py` | **Step 3a.** Reads all `*_error.csv` files and produces grouped bar charts, boxplots, and a summary CSV in `results/`. |
| `plot_rms_comparison.py` | **Step 3b.** Generates Mean / Median / RMS comparison charts — shows why per-round means (~0.7 m) and pooled RMS (~1.6 m) are both valid but measure different things. |
| `parse_raw_observables.py` | Low-level parser for RINEX 2/3 and NovAtel `RANGECMPB` / `RANGE` binary/ASCII raw satellite observables. |
| `hatch_filter.py` | Carrier-Smoothed Pseudorange (CSP) engine reducing pseudorange noise using carrier phase with cycle slip detection. |
| `doppler_multipath_filter.py` | Doppler range rate consistency filter identifying and flagging NLOS specular building reflections. |
| `process_raw_radio_pipeline.py` | Automated batch pipeline parsing raw radio logs, running Hatch & Doppler filtering, and extracting ML satellite features. |

---

## Results

All output figures are in `results/`. Key metrics (horizontal error):

| Configuration | Mean | Median | RMS (pooled) |
|---|---|---|---|
| SPP (Basic) | ~2–4 m | — | — |
| B2B (PPP-B2b) | ~0.7 m | — | ~1.6 m |
| L5 (Dual-freq) | ~0.6 m | — | ~1.5 m |

> **Note on Round 3 B2B:** that session was captured during the PPP convergence
> phase (short session, filter not yet converged), so its mean error is an outlier
> relative to Rounds 1 and 2.

---

## Requirements

```bash
pip install -r requirements.txt
```

Dependencies: `pandas`, `pyproj`, `matplotlib`, `numpy`, `openpyxl`

---

## Data

Raw logs are **not** included in this repository (see `.gitignore`). The parsing
logic for every supported format is in `src/parse_gnss_log.py`.

---

## Status

Data collection and evaluation complete. Results documented in `results/summary_table.csv`.
