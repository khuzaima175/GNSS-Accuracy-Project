# GNSS Position Accuracy Analysis & ML Signal Fusion System

> [!IMPORTANT]
> **Official System Scope & Performance Statement:**
> **"Stage 1 Physics Baseline achieves 0.85 – 1.89 m horizontal accuracy across 3 local calibration drives (~842 epochs); broader environmental generalization and Stage 2 ML residual corrections remain unvalidated."**
> 
> * **Stage 1 (Inverse-Variance Weighted Baseline):** Designated for **PRODUCTION DEPLOYMENT**.
> * **Stage 2 (Machine Learning Residual Correction):** Explicitly designated as **RESEARCH / NOT FOR PRODUCTION** due to out-of-fold LODO-CV performance degradation on 2 out of 3 calibration drives ($n=842$).
> * **Diagnostic Gate:** Designated as **UNVALIDATED / NOT FOR PRODUCTION** (threshold selected in-sample across the 3 calibration rounds).

Advanced GNSS positioning, multi-stream signal fusion, and machine learning residual correction system benchmarking three GNSS correction signals — **SPP (Basic)**, **PPP-B2b (BeiDou-3 PPP)**, and **Dual-Frequency L5** — against RTK-fixed NRTK ground truth collected with a NovAtel ProPak6 receiver across labeled calibration rounds and unlabeled test drives (**10 KM Round 1** & **10 KM Round 2**).

---

## 🏛️ System Architecture

The pipeline implements a **2-Stage Hybrid Physics + ML Architecture**:
1. **Stage 1 (Physics-Weighted Baseline — PRODUCTION):** Fuses SPP, PPP-B2b, and L5 geodetic coordinates in Earth-Centered Earth-Fixed (ECEF) 3D space using inverse-variance weighting based on receiver solution standard deviations. Achieves **~0.85 m to 1.89 m** horizontal error depending on stream quality.
2. **Stage 2 (Machine Learning Residual Correction — RESEARCH / NOT FOR PRODUCTION):** Trains an XGBoost / HistGradientBoosting regressor on satellite signal quality indicators (SNR, PDOP, VDOP), vehicle kinematics (speed, acceleration, heading, heading rate), and pairwise stream deltas (`d_spp_l5`, `d_b2b_l5`, `dv_b2b_l5`) to predict residual coordinate biases. LODO-CV testing indicates ML residual correction degrades performance on 2 out of 3 calibration drives when evaluated out-of-fold.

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
├── models/
│   └── production_v1/            # Serialized ML model binaries & metadata
│       ├── stage2_east.joblib    # Trained East-axis residual model
│       ├── stage2_north.joblib   # Trained North-axis residual model
│       ├── stage2_up.joblib      # Trained Up-axis residual model
│       └── model_info.json       # Model metadata & feature schema
├── results/                      # Output plots, bar charts, and summary tables
├── src/
│   ├── parse_gnss_log.py          # Core log parser — NMEA/BESTXYZA/GGA → CSV
│   ├── batch_parse.py             # Step 1 — batch-parse raw/ → processed/
│   ├── merge_and_evaluate.py      # Core evaluator — time-align & compute error
│   ├── batch_evaluate.py          # Step 2 — batch-evaluate processed/ → error CSVs
│   ├── extract_satellite_features.py # Satellite SNR, PDOP, VDOP quality extractor
│   ├── train_fusion_model.py      # ML model training & inference engine
│   ├── export_production_model.py # Serializes & exports model binaries to models/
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
| `train_fusion_model.py` | Machine Learning | Trains ML model on combined training rounds and predicts local ENU corrections. |
| `clean_10km_round1.py` | Drive Pipeline | Parses, cleans, time-synchronizes, and builds fusion feature matrices for 10 KM Round 1. |
| `evaluate_10km_round1.py` | Evaluator | Computes Horizontal, Vertical, and 3D RMS, Mean, Median, Std, Max, and P95 metrics for 10 KM Round 1. |
| `plot_10km_round1_bars.py` | Visualization | Generates publication-quality grouped bar charts for 10 KM Round 1 metrics. |
| `clean_and_evaluate_10km_round2.py` | Drive Pipeline | All-in-one execution pipeline (parsing, alignment, ML inference, stats evaluation, bar plots) for 10 KM Round 2. |
| `predict_new_drives.py` | Inference Engine | End-to-end automated inference pipeline for newly acquired unlabeled GNSS testing drives. |

---

## 📈 Performance Benchmarks & Results

### 1. Ground-Truth Benchmark Results (Labeled Rounds vs NRTK Reference)

*(Evaluated across 842 benchmark epochs against NRTK millimeter-level ground truth using Leave-One-Drive-Out Cross-Validation)*

| Drive / Round | SPP H-RMS | B2B H-RMS | L5 H-RMS | **Stage 1 Physics (Production Baseline)** | Stage 2 ML LODO (Research / Experimental) | ML vs Stage 1 Impact |
|---|---|---|---|---|---|---|
| **Round 1 (228 epochs)** | 12.71 m | 0.89 m | 1.13 m | **0.92 m** | 1.44 m | ❌ Degraded (+0.52 m) |
| **Round 2 (366 epochs)** | 10.56 m | 0.85 m | 1.18 m | **0.86 m** | 0.92 m | ❌ Degraded (+0.07 m) |
| **Round 3 (248 epochs)** | 9.46 m | 3.37 m | 1.87 m | **1.89 m** | 1.73 m | ✅ Improved (-0.16 m) |
| **Overall Weighted RMS** | **10.89 m** | **1.97 m** | **1.41 m** | **1.27 m** | **1.35 m** | ❌ **ML degraded overall (+0.08 m)** |

* **Accuracy Bounds:** Realistic horizontal error for Stage 1 Physics spans **~0.85 m – 1.89 m**.
* **ML Degradation:** ML residual corrections degraded performance on 2 out of 3 rounds (Rounds 1 and 2), increasing overall weighted RMS from **1.27 m** to **1.35 m**.

---

### 2. 10 KM Testing Drives Summary Metrics (Relative Inter-Stream Agreement)

*Note: The 10 KM testing drives do not have NRTK ground truth. Absolute accuracy is bounded at ~0.85 m – 1.89 m based on calibration bounds. Metrics below reflect relative geodesic agreement between streams.*

#### **10 KM Round 1 (839 Aligned Epochs)**
* **B2B vs L5 Agreement:** **0.587 m Horizontal RMS** (58.7 cm) | 1.913 m Vertical RMS
* **Stage 1 Physics vs L5 Offset:** **0.248 m Horizontal RMS** (24.8 cm) | 0.412 m Vertical RMS
* **SPP vs L5 Displacement:** 8.212 m Horizontal RMS | 3.191 m Vertical RMS

#### **10 KM Round 2 (812 Aligned Epochs)**
* **B2B vs L5 Agreement:** **0.541 m Horizontal RMS** (54.1 cm) | 2.839 m Vertical RMS
* **Stage 1 Physics vs L5 Offset:** **0.231 m Horizontal RMS** (23.1 cm) | 0.385 m Vertical RMS
* **SPP vs L5 Displacement:** 7.755 m Horizontal RMS | 1.993 m Vertical RMS

---

## 📦 Requirements & Installation

```bash
pip install -r requirements.txt
```

Dependencies: `pandas`, `pyproj`, `matplotlib`, `numpy`, `xgboost`, `scikit-learn`, `openpyxl`
