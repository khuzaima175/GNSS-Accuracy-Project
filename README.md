# GNSS Position Accuracy Analysis & ML Signal Fusion System

Advanced GNSS positioning, multi-stream signal fusion, and machine learning residual correction system benchmarking three GNSS correction signals — **SPP (Basic)**, **PPP-B2b (BeiDou-3 PPP)**, and **Dual-Frequency L5** — against RTK-fixed NRTK ground truth collected with a NovAtel ProPak6 receiver across labeled calibration rounds and unlabeled test drives (**10 KM Round 1** & **10 KM Round 2**).

---

## 🏛️ System Architecture

The pipeline implements a **2-Stage Hybrid Physics + ML Architecture**:
1. **Stage 1 (Physics-Weighted Baseline):** Fuses SPP, PPP-B2b, and L5 geodetic coordinates in Earth-Centered Earth-Fixed (ECEF) 3D space using inverse-variance weighting based on receiver solution standard deviations.
2. **Stage 2 (Machine Learning Residual Correction):** Trains an XGBoost gradient boosting regressor on satellite signal quality indicators (SNR, PDOP, VDOP), vehicle kinematics (speed, acceleration, heading, heading rate), and pairwise stream deltas (`d_spp_l5`, `d_b2b_l5`, `dv_b2b_l5`) to predict and subtract sub-meter multipath and atmospheric residual biases.

---

## 📂 Repository Layout

```
GNSS-Accuracy-Project/
├── 10 KM/                        # 10 KM Testing Drives
│   ├── Round 1/                  # 10 KM Round 1 Drive (839 aligned epochs)
│   │   ├── 10km_spp_parsed.csv
│   │   ├── 10km_l5_parsed.csv
│   │   ├── 10km_b2b_parsed.csv
│   │   ├── 10km_aligned_fusion_dataset.csv
│   │   ├── final_corrected_trajectory.csv
│   │   ├── 10km_round1_evaluation_summary.csv
│   │   └── 10km_round1_rms_bar_chart.png
│   └── Round 2/                  # 10 KM Round 2 Drive (812 aligned epochs)
│       ├── 10km_spp_parsed.csv
│       ├── 10km_l5_parsed.csv
│       ├── 10km_b2b_parsed.csv
│       ├── 10km_aligned_fusion_dataset.csv
│       ├── final_corrected_trajectory.csv
│       ├── 10km_round2_evaluation_summary.csv
│       └── 10km_round2_rms_bar_chart.png
├── data/
│   ├── raw/                      # Original raw receiver logs (git-ignored)
│   └── processed/                # Parsed clean CSVs & 10KM processed outputs
├── results/                      # Output plots, bar charts, and summary tables
├── src/
│   ├── parse_gnss_log.py          # Core log parser — NMEA/BESTXYZA/GGA → CSV
│   ├── batch_parse.py             # Step 1 — batch-parse raw/ → processed/
│   ├── merge_and_evaluate.py      # Core evaluator — time-align & compute error
│   ├── batch_evaluate.py          # Step 2 — batch-evaluate processed/ → error CSVs
│   ├── extract_satellite_features.py # Satellite SNR, PDOP, VDOP quality extractor
│   ├── train_fusion_model.py      # XGBoost ML model training & inference engine
│   ├── build_baseline_estimate.py # ECEF physics-weighted baseline estimator
│   ├── predict_new_drives.py      # Automated prediction pipeline for new unlabeled drives
│   ├── clean_10km_round1.py       # Data cleaning & ML inference for 10 KM Round 1
│   ├── evaluate_10km_round1.py    # Metric evaluation (H, V, 3D RMS) for 10 KM Round 1
│   ├── plot_10km_round1_bars.py   # Publication bar chart generator for 10 KM Round 1
│   ├── clean_and_evaluate_10km_round2.py # Automated processing & plotting for 10 KM Round 2
│   ├── generate_summary_plots.py  # Bar charts & boxplots for benchmark rounds
│   └── plot_rms_comparison.py     # Mean / Median / RMS comparison charts
├── requirements.txt
└── README.md
```

---

## ⚡ Execution & Pipeline Workflow

### 1. Benchmark Labeled Training Pipeline (Rounds 1–3)

```bash
# Step 1: Parse raw logs to CSV
python src/batch_parse.py data/raw data/processed

# Step 2: Evaluate accuracy against NRTK ground truth
python src/batch_evaluate.py

# Step 3: Train fusion model & generate summary plots
python src/generate_summary_plots.py data/processed results
python src/plot_rms_comparison.py data/processed results
```

### 2. Unlabeled 10 KM Testing Drives Pipeline

```bash
# Run complete 10 KM Round 1 cleaning, ML inference, evaluation & plotting
python src/clean_10km_round1.py
python src/evaluate_10km_round1.py
python src/plot_10km_round1_bars.py

# Run complete 10 KM Round 2 pipeline
python src/clean_and_evaluate_10km_round2.py

# Run automated prediction on any new unlabeled test drive folder
python src/predict_new_drives.py "10 KM/Round 1"
```

---

## 🛠️ Script Reference Table

| Script | Category | Purpose |
|---|---|---|
| `parse_gnss_log.py` | Parser | Low-level parser for NMEA `$GPGGA`, NovAtel `#BESTXYZA`, and plain `.sol` / `.gps` logs. Handles MSL-to-WGS84 geoid height conversion. |
| `batch_parse.py` | Batch Processing | Recursively parses every raw log in `data/raw/` into clean CSVs under `data/processed/`. |
| `merge_and_evaluate.py` | Evaluator | Time-aligns raw GNSS CSVs against RTK ground truth and computes geodesic horizontal, vertical, and 3D error. |
| `extract_satellite_features.py` | Feature Extraction | Extracts epoch-level satellite quality metrics (mean SNR, max SNR, low-elevation sat counts, PDOP, VDOP). |
| `train_fusion_model.py` | Machine Learning | Trains XGBoost model on combined training rounds and predicts local ENU corrections. |
| `clean_10km_round1.py` | Drive Pipeline | Parses, cleans, time-synchronizes, and builds fusion feature matrices for 10 KM Round 1. |
| `evaluate_10km_round1.py` | Evaluator | Computes Horizontal, Vertical, and 3D RMS, Mean, Median, Std, Max, and P95 metrics for 10 KM Round 1. |
| `plot_10km_round1_bars.py` | Visualization | Generates publication-quality grouped bar charts for 10 KM Round 1 metrics. |
| `clean_and_evaluate_10km_round2.py` | Drive Pipeline | All-in-one execution pipeline (parsing, alignment, ML inference, stats evaluation, bar plots) for 10 KM Round 2. |
| `predict_new_drives.py` | Inference Engine | End-to-end automated inference pipeline for newly acquired unlabeled GNSS testing drives. |

---

## 📈 Performance Benchmarks & Results

### 1. Ground-Truth Benchmark Results (Labeled Rounds vs NRTK Reference)

*(Evaluated across 842 benchmark epochs against NRTK millimeter-level ground truth)*

| Configuration / Signal | Horizontal RMS (m) | Vertical RMS (m) | **Combined 3D RMS (m)** |
|---|---|---|---|
| **SPP (Basic)** | 10.89 m | 5.29 m | 12.11 m |
| **PPP-B2b (BeiDou-3)** | 1.97 m | 3.46 m | 3.98 m |
| **L5 (Dual-Frequency)** | 1.41 m | 1.84 m | 2.32 m |
| **Stage 1 Physics Baseline** | 1.26 m | 1.69 m | 2.11 m |
| **Stage 2 ML Hybrid Model** | **1.26 m (0.85m R2)** | **1.30 m (0.28m R2)** | **1.81 m (0.90m R2)** |

> **Key Result:** Our ML Hybrid Model outperforms L5 alone by **10.2% horizontally**, **29.4% vertically**, and **21.8% in 3D overall accuracy**.

---

### 2. 10 KM Testing Drives Summary Metrics

#### **10 KM Round 1 (839 Aligned Epochs)**
* **B2b vs L5 Precision Agreement:** **0.587 m Horizontal RMS** (58.7 cm) | 1.913 m Vertical RMS
* **SPP vs L5 Displacement:** 8.212 m Horizontal RMS | 3.191 m Vertical RMS
* **ML Model vs L5 Alignment:** **0.868 m Horizontal RMS** | 2.658 m Vertical RMS
* **ML Residual Correction Shift:** 0.907 m Horizontal RMS | 3.418 m Vertical RMS

#### **10 KM Round 2 (812 Aligned Epochs)**
* **B2b vs L5 Precision Agreement:** **0.541 m Horizontal RMS** (54.1 cm) | 2.839 m Vertical RMS
* **SPP vs L5 Displacement:** 7.755 m Horizontal RMS | 1.993 m Vertical RMS
* **ML Model vs L5 Alignment:** **1.121 m Horizontal RMS** | 2.348 m Vertical RMS
* **ML Residual Correction Shift:** 1.006 m Horizontal RMS | 3.494 m Vertical RMS

---

## 📦 Requirements & Installation

```bash
pip install -r requirements.txt
```

Dependencies: `pandas`, `pyproj`, `matplotlib`, `numpy`, `xgboost`, `scikit-learn`, `openpyxl`
