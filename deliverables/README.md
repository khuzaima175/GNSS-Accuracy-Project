# Master Deliverables Index: GNSS Multi-Stream Signal Fusion & Positioning System

This directory contains the official deliverable package, production software binaries, complete project source archives, data tables, map visualizations, performance charts, and technical reports.

---

## 📂 Deliverables Inventory & Package Overview

### 📦 1. Production Packages & Source Archives

| File Name | File Type | Description |
| :--- | :--- | :--- |
| **[production/](file:///g:/Important%20Projects/GNSS-Accuracy-Project/production/)** | Standalone Package | **Standalone Production Deployment Package**. Contains `run_pipeline.py` (with `--enable-experimental-ml`), core execution modules, pre-trained `stage2_up.joblib` model binary, `model_info.json` calibration metadata, 6-state Kalman filter, RTS backward smoother, RAIM gating, inference CLI, and `requirements.txt`. |
| **[verification/](file:///g:/Important%20Projects/GNSS-Accuracy-Project/verification/)** | Test Suite | **Gold-Standard Verification Harness**. Contains `verify_step3_lodo_cv.py` (LODO-CV engine supporting `--model xgboost` and `--model lightgbm`), `verify_step4_determinism.py`, and `verify_step2_pretrained_vs_retrained.py`. |

---

### 📄 2. Reports & Executive Technical Documentation

| File Name | Description |
| :--- | :--- |
| **[README.md](file:///g:/Important%20Projects/GNSS-Accuracy-Project/README.md)** | Root project documentation, system architecture, dataset verification, and script reference table. |
| **[production/README.md](file:///g:/Important%20Projects/GNSS-Accuracy-Project/production/README.md)** | Dedicated manual for the standalone production deployment package and CLI runner. |
| **[MASTER_PROJECT_COMPREHENSIVE_REPORT.md](file:///g:/Important%20Projects/GNSS-Accuracy-Project/MASTER_PROJECT_COMPREHENSIVE_REPORT.md)** | Complete comprehensive technical design report with 5-Tier statistical audit addendum. |
| **[STATISTICAL_VALIDITY_AUDIT_REPORT.md](file:///g:/Important%20Projects/GNSS-Accuracy-Project/STATISTICAL_VALIDITY_AUDIT_REPORT.md)** | Gold-standard 5-Tier statistical and metrological audit report. |

---

### 📊 3. Master Data Tables & CSV Exports

| File Name | Records / Scope | Description |
| :--- | :---: | :--- |
| **[all_epochs_master_trajectory.csv](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/all_epochs_master_trajectory.csv)** | `2,493` Epochs | Combined master trajectory CSV containing epoch-by-epoch lat/lon/height positions across all 5 drives. |
| **[compact_positioning_10km_drives.csv](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/compact_positioning_10km_drives.csv)** | `1,651` Epochs | Presentation table formatting 3D position strings `"Latitude, Longitude (Height_m)"` for the unlabeled 10 KM testing drives. |
| **[benchmark_ground_truth_comparison.csv](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/benchmark_ground_truth_comparison.csv)** | `842` Epochs | Epoch-by-epoch metric horizontal/vertical error comparison vs NovAtel NRTK ground truth for benchmark calibration rounds. |

---

### 🎨 4. Maps & Benchmark Visualization Artifacts

| File Name | Description |
| :--- | :--- |
| **[20km_combined_rts_trajectories.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/20km_combined_rts_trajectories.png)** | High-resolution combined trajectory map of 10 KM Round 1 + Round 2 (~20 KM total path). |
| **[rts_smoother_comparison.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/rts_smoother_comparison.png)** | Rauch-Tung-Striebel (RTS) forward-backward trajectory smoothing diagnostic figure. |
| **[rts_trajectory_zoom_comparison.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/rts_trajectory_zoom_comparison.png)** | Zoomed 90-degree corner comparison showing elimination of turning phase lag. |
| **[tunnel_stress_test_analysis.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/tunnel_stress_test_analysis.png)** | 100% GNSS blackout dead-reckoning drift analysis across 5s, 15s, 30s, and 60s tunnels. |
| **[stress_test_partial_outage_analysis.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/stress_test_partial_outage_analysis.png)** | Multi-stream signal dropout analysis across individual GNSS stream losses. |
| **[raim_gating_analysis.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/raim_gating_analysis.png)** | Chi-Square ($\chi^2$) Normalized Innovation Squared (NIS) anomaly rejection distribution. |
| **[imm_filter_analysis.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/imm_filter_analysis.png)** | Interacting Multiple Model (IMM) 3-model kinematic probability switching diagnostics. |
| **[nhc_zupt_analysis.png](file:///g:/Important%20Projects/GNSS-Accuracy-Project/results/nhc_zupt_analysis.png)** | Non-Holonomic Constraints lateral non-slip and ZUPT stationary locking error reduction. |

---

## ⚡ Quick Start: How to Run the Production Tool

To process new GNSS test drive folders using the pre-built standalone production package:

1. **Install Python dependencies**:
   ```bash
   pip install -r production/requirements.txt
   ```
2. **Run automated inference on a drive folder (Production Standard)**:
   ```bash
   python production/run_pipeline.py "path/to/drive_folder"
   ```
3. **Run with Experimental ML enabled (Research Mode)**:
   ```bash
   python production/run_pipeline.py "path/to/drive_folder" --enable-experimental-ml
   ```
4. **Output Location**:
   The output clean CSV will be created inside the target drive folder as:
   `<drive_folder>/final_corrected_trajectory.csv`

---

## 📈 System Verified Key Performance Summary ($n=842$)

* **Stage 1 (Physics Inverse-Variance Baseline — PRODUCTION STANDARD):** Reduces raw SPP horizontal error from **10.89 m RMS** down to **1.265 m RMS (0.852 m Mean)** and vertical error to **1.686 m RMS (1.033 m Mean)** across local calibration rounds (**88.4% horizontal error reduction**).
* **Stage 3 (Constant-Velocity Kalman Filtering — PRODUCTION STANDARD):** Filters trajectory position and velocity in a 6-state East-North-Up (ENU) tangent space ($\mathbf{x} = [e, n, u, v_e, v_n, v_u]^T$), achieving **1.259 m Horizontal RMS (0.848 m Mean)**.
* **RTS Backward Smoothing (Offline Mode — PRODUCTION):** Reduces horizontal RMS to **1.235 m (0.833 m Mean)** ($p = 9.3 \times 10^{-6}$ statistically significant improvement).
* **Stage 2 (Vertical ML Residual Correction — EXPERIMENTAL):** Within-sample calibration achieves **0.645 m Mean / 1.292 m RMS** (LightGBM) and **0.698 m Mean / 1.326 m RMS** (XGBoost), with sub-34 cm height accuracy on clear-sky drives. *Note: Rigorous 5-tier audit proved that invariant tree models overfit session dynamics (+15.01 cm degradation out-of-fold, $p=1.98 \times 10^{-20}$); bypassed by default in production.*
