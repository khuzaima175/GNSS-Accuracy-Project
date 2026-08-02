# GNSS Multi-Stream Fusion Pipeline (Production Deployment Package)

Standalone production package for automated multi-stream GNSS trajectory processing, ML vertical residual correction, and 6-State Kalman filtering.

---

## ⚡ Quick Start: How to Run

### 1. Install Dependencies
Before running the pipeline, install the required packages:

```bash
pip install -r production/requirements.txt
```

### 2. Execute the Pipeline
Run the master execution script on any target drive folder containing raw or parsed SPP, B2B, and L5 log files:

```bash
python production/run_pipeline.py "path/to/drive_folder"
```

#### Example Commands:
```bash
# Run on 10 KM Round 1
python production/run_pipeline.py "10 KM/Round 1"

# Run on 10 KM Round 2
python production/run_pipeline.py "10 KM/Round 2"
```

### 3. Output Trajectory Location
The pipeline automatically generates a clean trajectory CSV saved directly inside the target drive folder:
```
<drive_folder>/final_corrected_trajectory.csv
```

---

## 📁 Package Directory Layout & File Explanations

```
production/
├── run_pipeline.py                # Master CLI execution tool
├── requirements.txt               # Python dependencies
├── README.md                      # Production deployment documentation
├── src/                           # Core execution modules
│   ├── predict_new_drives.py      # End-to-end inference & filtering orchestrator
│   ├── build_baseline_estimate.py # ECEF physics inverse-variance calculator (Stage 1)
│   ├── extract_satellite_features.py # NMEA / BESTXYZA satellite quality extractor
│   ├── parse_gnss_log.py          # Low-level NMEA/BESTXYZA/GGA solution log parser
│   ├── kalman_refine.py           # 6-State constant-velocity Kalman filter (Stage 3)
│   ├── export_production_model.py # Model exporter & calibration bounds generator
│   └── train_fusion_model.py      # XGBoost model definitions & LODO CV logic
└── models/
    └── production_v1/
        ├── stage2_up.joblib       # Pre-trained vertical residual ML model binary
        └── model_info.json        # Production metadata & 32-feature bounds registry
```

---

## 🔄 Model Retraining & Calibration Guide (How to Retrain on New Data)

If you acquire new GNSS drive data with NRTK ground truth (e.g. from new geographic regions, dense urban environments, or new receiver hardware) and want to retrain the Stage 2 XGBoost model and regenerate calibration bounds:

### Step 1: Prepare Labeled Benchmark Datasets
Parse raw logs and create synchronized fusion feature matrices and baseline error CSVs for each new training round:
```bash
python production/src/build_fusion_dataset.py <spp.csv> <b2b.csv> <l5.csv> <nrtk.csv> <output_fusion.csv>
python production/src/build_baseline_estimate.py <spp.csv> <b2b.csv> <l5.csv> <nrtk.csv> <output_baseline.csv>
```

### Step 2: Evaluate Out-of-Sample Retraining Performance (LODO-CV)
Run Leave-One-Drive-Out (LODO-CV) cross-validation across all training rounds to evaluate out-of-sample vertical error:
```bash
python production/src/train_fusion_model.py \
    round1_fusion.csv round1_baseline.csv \
    round2_fusion.csv round2_baseline.csv \
    round3_fusion.csv round3_baseline.csv
```

### Step 3: Export Retrained Model Weights & Updated Calibration Bounds
Train the final XGBoost vertical model on all available training epochs, compute 1st and 99th percentile calibration limits (including absolute height features `spp_height`, `b2b_height`, `l5_height`, `weighted_height`), and export serialized production artifacts:
```bash
python production/src/export_production_model.py
```
This script automatically generates and updates:
- `production/models/production_v1/stage2_up.joblib` (Pre-trained XGBoost vertical model binary)
- `production/models/production_v1/model_info.json` (32-feature metadata registry & OOD bounds)

### Step 4: Verify Bit-Exact Serialization & Hash Consistency
Run the automated verification suite to confirm model determinism:
```bash
python verification/verify_step2_pretrained_vs_retrained.py
python verification/verify_step3_lodo_cv.py
```

---

## 🔍 Detailed File Explanations

### 🛠️ Root Execution & Setup Files

#### `production/run_pipeline.py`
- **Role:** Master CLI entry point for executing production inference.
- **Functionality:** Adds `production/` and `production/src/` to `sys.path` and delegates command-line argument processing to `predict_new_drives.main()`.

#### `production/requirements.txt`
- **Role:** Dependencies required for standalone execution (`pandas`, `pyproj`, `scipy`, `xgboost`, `scikit-learn`, `joblib`, `openpyxl`, `osmnx`, `shapely`, `geopandas`).

#### `production/README.md`
- **Role:** Comprehensive operational manual and system documentation.

---

### ⚙️ Source Modules (`production/src/`)

#### `production/src/predict_new_drives.py`
- **Role:** Master inference and trajectory synthesis engine.
- **Workflow:**
  1. Auto-discovers SPP, B2B, and L5 stream files in the drive directory via `locate_drive_files()`.
  2. Parses logs (`parse_gnss_log.py`) and extracts satellite signal features (`extract_satellite_features.py`).
  3. Synchronizes stream timestamps ($\le 1.0\text{ s}$ tolerance) and computes the **Stage 1 ECEF Inverse-Variance Baseline** (`weighted_lat`, `weighted_lon`, `weighted_height`).
  4. Loads pre-trained `stage2_up.joblib` model to predict vertical residuals. Evaluates out-of-distribution (OOD) feature confidence via `check_feature_confidence()`; if feature limits are exceeded, sets `low_confidence=True` and falls back to Stage 1 height.
  5. Passes hybrid coordinates through a **Stage 3 6-State Kalman Filter** (`kalman_refine.py`) to generate continuous smoothed positions (`kalman_lat`, `kalman_lon`, `kalman_height`).

#### `production/src/build_baseline_estimate.py`
- **Role:** **Stage 1 Physics-Based Inverse-Variance Baseline Calculator**.
- **Functionality:** Converts geodetic lat/lon/height into 3D ECEF space, applies dynamic variance weights ($w = 1/\sigma^2$) derived from receiver position uncertainty (`std_x`, `std_y`, `std_z`), and computes the weighted average baseline.

#### `production/src/extract_satellite_features.py`
- **Role:** Satellite signal quality & geometry feature extractor.
- **Functionality:** Extracts 7 per-epoch features (`snr_mean`, `snr_std`, `snr_max`, `num_low_elev_sats`, `num_high_snr_sats`, `pdop`, `vdop`) from NMEA (`$GPGSV`/`$GPGSA`) or NovAtel `BESTXYZA` logs.

#### `production/src/parse_gnss_log.py`
- **Role:** Multi-format raw solution log parser.
- **Functionality:** Reads NMEA GGA sentences, NovAtel ASCII `BESTXYZA` logs, and RTKLIB `.sol` files, outputting normalized DataFrames with UTC timestamps and standard error fields.

#### `production/src/kalman_refine.py`
- **Role:** **Stage 3 Continuous 6-State Kalman Tracking Filter**.
- **Functionality:** Filters position and velocity in a local East-North-Up (ENU) tangent plane using a 6-state constant-velocity model ($\mathbf{x} = [e, n, u, v_e, v_n, v_u]^T$), eliminating position jitter and high-frequency noise.

#### `production/src/export_production_model.py`
- **Role:** Maintenance tooling for model serialization & calibration bounds generation (not invoked at inference runtime).
- **Functionality:** Trains XGBoost residual model on all benchmark training epochs, computes 99th-percentile feature calibration bounds, and exports `stage2_up.joblib` and `model_info.json`.

#### `production/src/train_fusion_model.py`
- **Role:** Maintenance tooling for ML feature definition and LODO cross-validation (manual retraining workflow, not automated in CI/CD).
- **Functionality:** Contains the 32-feature matrix layout, local ENU target residual conversions, and Leave-One-Round-Out cross-validation routines.

---

### 📦 Models & Metadata (`production/models/production_v1/`)

#### `production/models/production_v1/stage2_up.joblib`
- **Role:** Pre-trained vertical height residual XGBoost model binary (230 KB).
- **Verified SHA-256 Hash:** `317002e39ae91a37d6487b4095caf4651ab2cfc42e77892dde916d4747ecdd71`
- **Verified MD5 Hash:** `13af4217b2b95c2230558d6b921d9ebd`

#### `production/models/production_v1/model_info.json`
- **Role:** Production metadata and feature calibration bounds registry.
- **Functionality:** Stores model version (`production_v1`), backend (`XGBoost`), 32 feature column schema, and per-feature calibration statistics (including lower/upper limits for absolute heights `spp_height`, `b2b_height`, `l5_height`, `weighted_height`) used by the OOD confidence gate.

---

## 🏛️ 3-Stage Hybrid Architecture Summary

1. **Stage 1 (Physics Inverse-Variance Baseline):** Blends SPP, PPP-B2b, and L5 coordinates in 3D ECEF space using receiver variance weights ($w = 1/\sigma^2$). Handles horizontal positioning $(Lat, Lon)$ with **1.265 m overall RMS accuracy**.
2. **Stage 2 (Pre-Trained ML Vertical Residual Model):** Applies pre-trained XGBoost vertical residual model (`stage2_up.joblib`) to correct vertical height errors. (Raw ungated LODO-CV vertical RMS improves from 1.686 m to 1.326 m; LODO-CV out-of-sample vertical mean error is 0.698 m).
3. **Stage 3 (Constant-Velocity Kalman Filtering):** Filters the hybrid trajectory with a 6-state Kalman tracking filter to eliminate high-frequency position jitter.

---

## 📊 Output CSV Trajectory Schema (`final_corrected_trajectory.csv`)

| Column Name | Description |
| :--- | :--- |
| `timestamp_utc` | 1 Hz UTC timestamp |
| `spp_lat`, `spp_lon`, `spp_height` | Basic SPP receiver raw fix |
| `weighted_lat`, `weighted_lon`, `weighted_height` | **Stage 1 Physics Baseline** coordinates |
| `corrected_lat`, `corrected_lon`, `corrected_height` | **Stage 2 ML Hybrid** coordinates (`corrected_lat/lon` = `weighted_lat/lon`; `corrected_height` = `weighted_height + pred_up`) |
| `kalman_lat`, `kalman_lon`, `kalman_height` | **Stage 3 Kalman Filtered** continuous trajectory coordinates |
| `low_confidence` | Boolean flag (`True`/`False`); `True` indicates features exceeded calibration bounds, triggering fallback to Stage 1 height |

---

## 🛡️ Empirical Determinism & Verification Guarantees

All production model binaries and pipeline routines are empirically verified for bit-exact reproducibility:
- **Model Binary SHA-256:** `317002e39ae91a37d6487b4095caf4651ab2cfc42e77892dde916d4747ecdd71`
- **Model Binary MD5:** `13af4217b2b95c2230558d6b921d9ebd`
- **Inference Output Trajectory SHA-256:** `72a7becadf027314df822655cec535fa95d801a98b793398f542aacc83bcdde1`
- **LODO CV Pooled Horizontal RMS:** Stage 1 Physics: `1.265 m`
- **LODO CV Pooled Vertical RMS (Raw Model):** Stage 1 Physics: `1.686 m` $\rightarrow$ Stage 2 ML (Ungated): `1.326 m`
- **LODO CV Out-of-Sample Vertical Mean Error:** `0.698 m`
