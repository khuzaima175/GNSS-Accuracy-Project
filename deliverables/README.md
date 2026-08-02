# Master Deliverables Index: GNSS Multi-Stream Signal Fusion & Positioning System

This directory contains the official deliverable package, production software binaries, complete project source archives, data tables, map visualizations, performance charts, and technical reports.

---

## 📂 Deliverables Inventory & Package Overview

### 📦 1. Production Packages & Source Archives

| File Name | File Type | Size | Description |
| :--- | :--- | :---: | :--- |
| **[GNSS_Production_Tool_v1.0.zip](file:///g:/GNSS-Accuracy-Project/deliverables/GNSS_Production_Tool_v1.0.zip)** | Zip Archive | `0.13 MB` | **Standalone Production Deployment Package**. Contains `run_pipeline.py`, core execution modules, pre-trained `stage2_up.joblib` XGBoost model binary, `model_info.json` calibration metadata, 6-state Kalman filter, inference CLI, and `requirements.txt`. |
| **[GNSS_Full_Project_Archive.zip](file:///g:/GNSS-Accuracy-Project/deliverables/GNSS_Full_Project_Archive.zip)** | Zip Archive | `22.85 MB` | **Complete Full Project Source Archive**. Includes all raw/processed datasets (2,493 epochs across 5 drives), research scripts (`src/`), verification suites, trained models, visual maps, and system documentation. |

---

### 📄 2. Reports & Executive Technical Documentation

| File Name | Description |
| :--- | :--- |
| **[gnss_multi_stream_fusion_report.pdf](file:///g:/GNSS-Accuracy-Project/deliverables/gnss_multi_stream_fusion_report.pdf)** | Official PDF System Performance Report. |
| **[README.md](file:///g:/GNSS-Accuracy-Project/README.md)** | Root project documentation, system architecture, dataset verification, and script reference table. |
| **[PROJECT_EXPLAINER.md](file:///g:/GNSS-Accuracy-Project/PROJECT_EXPLAINER.md)** | Comprehensive 11-part technical guide explaining every stage from raw satellite logs to final 3D position estimates. |

---

### 📊 3. Master Data Tables & CSV Exports

| File Name | Records / Scope | Description |
| :--- | :---: | :--- |
| **[all_epochs_master_trajectory.csv](file:///g:/GNSS-Accuracy-Project/deliverables/all_epochs_master_trajectory.csv)** | `2,493` Epochs | Combined master trajectory CSV containing epoch-by-epoch lat/lon/height positions for SPP, PPP-B2b, L5, Stage 1, Stage 2, Stage 3, and Ground Truth across all 5 drives. |
| **[compact_positioning_10km_drives.csv](file:///g:/GNSS-Accuracy-Project/deliverables/compact_positioning_10km_drives.csv)** | `1,651` Epochs | Presentation table formatting 3D position strings `"Latitude, Longitude (Height_m)"` for the unlabeled 10 KM testing drives. |
| **[compact_accuracy_error_comparison.csv](file:///g:/GNSS-Accuracy-Project/deliverables/compact_accuracy_error_comparison.csv)** | `842` Epochs | Epoch-by-epoch metric horizontal/vertical error comparison vs NRTK ground truth for benchmark calibration rounds. |
| **[summary_table.csv](file:///g:/GNSS-Accuracy-Project/deliverables/summary_table.csv)** | Summary Matrix | Executive metric table summarizing Mean, Median, RMS, Std, Max, and P95 horizontal/vertical errors. |

---

### 🎨 4. Maps & Benchmark Visualization Artifacts

| File Name | Description |
| :--- | :--- |
| **[mapmatch_trajectory_comparison.png](file:///g:/GNSS-Accuracy-Project/deliverables/mapmatch_trajectory_comparison.png)** | Multi-panel NRTK ground-truth benchmark trajectory snapping map across Rounds 1, 2, and 3. |
| **[mapmatch_gains.png](file:///g:/GNSS-Accuracy-Project/deliverables/mapmatch_gains.png)** | Horizontal RMS & Median error reduction bar charts showing HMM map-matching performance. |
| **[10km_combined_trajectories.png](file:///g:/GNSS-Accuracy-Project/deliverables/10km_combined_trajectories.png)** | 1:1 scale geographical & local ENU metric (East vs North meters) trajectory maps for the unlabeled 10 KM test drives. |
| **[10km_round1_trajectory.png](file:///g:/GNSS-Accuracy-Project/deliverables/10km_round1_trajectory.png)** | 10 KM Round 1 model reading trajectory map with Start `*` and End `X` markers. |
| **[10km_round2_trajectory.png](file:///g:/GNSS-Accuracy-Project/deliverables/10km_round2_trajectory.png)** | 10 KM Round 2 model reading trajectory map with Start `*` and End `X` markers. |
| **[FINAL_achievement_bar.png](file:///g:/GNSS-Accuracy-Project/deliverables/FINAL_achievement_bar.png)** | Overall pipeline performance achievement summary bar chart. |
| **[fusion_performance_comparison.png](file:///g:/GNSS-Accuracy-Project/deliverables/fusion_performance_comparison.png)** | Multi-stream error comparison chart (SPP vs B2B vs L5 vs Stage 1 vs Stage 2 vs Stage 3). |
| **[part5_final_benchmark_summary.png](file:///g:/GNSS-Accuracy-Project/deliverables/part5_final_benchmark_summary.png)** | Consolidated 3D error comparison chart across all calibration rounds. |
| **[10km_round1_rms_bar_chart.png](file:///g:/GNSS-Accuracy-Project/deliverables/10km_round1_rms_bar_chart.png)** | 10 KM Round 1 inter-stream geodesic agreement bar chart. |
| **[10km_round2_rms_bar_chart.png](file:///g:/GNSS-Accuracy-Project/deliverables/10km_round2_rms_bar_chart.png)** | 10 KM Round 2 inter-stream geodesic agreement bar chart. |
| **[10km_both_rounds_combined_comparison.png](file:///g:/GNSS-Accuracy-Project/deliverables/10km_both_rounds_combined_comparison.png)** | Combined inter-stream agreement summary for both 10 KM test drives. |

---

## ⚡ Quick Start: How to Run the Production Tool

To process new GNSS test drive folders using the pre-built standalone production package:

1. **Extract `GNSS_Production_Tool_v1.0.zip`** to any directory.
2. **Install Python dependencies**:
   ```bash
   pip install -r production/requirements.txt
   ```
3. **Run automated inference on a drive folder**:
   ```bash
   python production/run_pipeline.py "path/to/drive_folder"
   ```
4. **Output Location**:
   The output clean CSV will be created inside the target drive folder as:
   `<drive_folder>/final_corrected_trajectory.csv`

---

## 📈 System Key Performance Summary

* **Stage 1 (Physics Inverse-Variance Baseline — PRODUCTION):** Reduces raw SPP horizontal error from **10.89 m** down to **~0.85 m – 1.89 m** across local calibration rounds.
* **Stage 2 (XGBoost ML Vertical Residual Correction):** Predicts non-linear atmospheric vertical biases, improving vertical mean error by **37.7%** (down to **0.641 m**).
* **Stage 3 (Constant-Velocity Kalman Filtering):** Filters trajectory position and velocity in a 6-state East-North-Up (ENU) tangent space ($\mathbf{x} = [e, n, u, v_e, v_n, v_u]^T$), eliminating position jitter.
