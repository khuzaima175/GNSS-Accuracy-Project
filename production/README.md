# GNSS Multi-Stream Precision Positioning Engine (Production Package)

Standalone, zero-hardware production package for automated multi-stream GNSS trajectory processing, physics-based multi-stream fusion, and 6-State Kalman trajectory smoothing.

---

## ⚡ Quick Start: How to Run

### 1. Install Dependencies
```bash
pip install -r production/requirements.txt
```

### 2. Execute the Pipeline

#### Mode A: Process Raw Drive Folders (Production Standard: Stage 1 + Stage 3)
Automatically parses raw `.sol` and `.csv` logs, extracts satellite geometry (PDOP/VDOP/SNR), blends Stage 1 ECEF inverse-variance physics, checks OOD calibration bounds, and smooths the trajectory with Stage 3 Kalman filtering:
```bash
python production/run_pipeline.py "10 KM/Round 1"
```

#### Mode B: Process with Experimental ML Enabled (Research Mode)
Applies pre-trained Stage 2 ML vertical residual model (`stage2_up.joblib`) with calibrated out-of-fold warning and OOD safety gate:
```bash
python production/run_pipeline.py "10 KM/Round 1" --enable-experimental-ml
```

#### Mode C: Process Cleaned / Aligned Datasets (Grand Master Mode)
Runs end-to-end multi-stream fusion with IMM mode switching, vehicle Non-Holonomic Constraints (NHC), $\chi^2$ RAIM anomaly gating, and RTS optimal backward smoothing:
```bash
python production/run_pipeline.py "10 KM/Round 1/10km_aligned_fusion_dataset.csv"
```

### 3. Output Trajectory
The pipeline automatically writes a clean trajectory CSV:
* Real-Time Mode: `<drive_folder>/final_corrected_trajectory.csv`
* Grand Master Mode: `<dataset_stem>_grand_master_trajectory.csv`

---

## 📊 Verified Production Accuracy ($n = 842$ Benchmark Epochs)

* **Stage 1 Physics Baseline (Production Standard):** **1.265 m Horizontal RMS (0.852 m Mean) / 1.686 m Vertical RMS (1.033 m Mean)** (88.4% horizontal error reduction vs. raw GPS).
* **Stage 3 Kalman Smoothing (Production Standard):** **1.259 m Horizontal RMS (0.848 m Mean)** (Jitter-free Newtonian kinematics).
* **RTS Backward Smoothing (Production Offline):** **1.235 m Horizontal RMS (0.833 m Mean)** ($p = 9.3 \times 10^{-6}$ statistically significant gain).
* **Stage 2 Vertical ML (Experimental Research Module):** **1.292 m Vertical RMS (0.645 m Mean)** via LightGBM / **1.326 m Vertical RMS (0.698 m Mean)** via XGBoost. *Note: Audited out-of-fold evaluations confirmed that invariant tree models overfit session noise (+15.01 cm degradation on unseen environments, $p = 1.98 \times 10^{-20}$); bypassed by default in production.*

---

## 📁 Package Directory Layout

```
production/
├── run_pipeline.py                # Unified CLI execution entrypoint (--enable-experimental-ml)
├── requirements.txt               # Production dependencies
├── README.md                      # Production deployment manual
├── src/                           # Core execution modules
│   ├── predict_new_drives.py      # Real-time inference engine + OOD Safety Gate
│   ├── build_baseline_estimate.py # ECEF physics inverse-variance calculator (Stage 1)
│   ├── extract_satellite_features.py # NMEA / BESTXYZA satellite quality extractor
│   ├── parse_gnss_log.py          # Low-level NMEA/BESTXYZA/GGA log parser
│   ├── kalman_refine.py           # 6-State constant-velocity Kalman filter (Stage 3)
│   ├── kalman_rts_smoother.py     # Rauch-Tung-Striebel (RTS) optimal backward smoother
│   ├── kalman_raim_gated.py       # χ² RAIM / FDE innovation gating & fault exclusion
│   ├── kalman_imm_filter.py       # Interacting Multiple Model (IMM) filter
│   ├── kalman_nhc_zupt_filter.py  # Vehicle Non-Holonomic Constraints + ZUPT
│   ├── run_grand_master_pipeline.py # Grand Master unified pipeline runner
│   ├── export_production_model.py # Model exporter & calibration bounds generator
│   └── train_fusion_model.py      # Model training & LODO-CV engine
└── models/
    └── production_v1/
        ├── stage2_up.joblib       # Research vertical ML binary
        └── model_info.json        # Production metadata & 12-feature calibration bounds
```

---

## 🧪 Verification & Determinism Commands

Confirm model hashes and cross-validation directly from the root workspace:

```bash
# 1. Run unit test suite
python tests/test_pipeline.py

# 2. Verify full LODO-CV cross-validation metrics
python verification/verify_step3_lodo_cv.py --model xgboost
python verification/verify_step3_lodo_cv.py --model lightgbm

# 3. Verify bit-exact model binary export (SHA-256: 317002e39ae9...)
python verification/verify_step4_determinism.py

# 4. Verify pre-trained vs retrained trajectory match
python verification/verify_step2_pretrained_vs_retrained.py
```
