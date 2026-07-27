# GNSS Multi-Stream Fusion Files & Derived Kinematic Values Explanation

## 1. Overview of Fusion Scripts in `src/`

| Script File | Purpose & Role | Key Inputs | Output |
| :--- | :--- | :--- | :--- |
| **[build_fusion_dataset.py](file:///g:/GNSS-Accuracy-Project/src/build_fusion_dataset.py)** | Synchronizes SPP, B2B, L5, and NRTK truth data at each epoch based on SPP timestamps. Computes derived kinematic features (speed, acceleration, heading, heading rate) and inter-stream position deltas. | Parsed CSVs (`spp.csv`, `b2b.csv`, `l5.csv`, `nrtk.csv`) | `roundN_fusion_dataset.csv` |
| **[batch_build_fusion_dataset.py](file:///g:/GNSS-Accuracy-Project/src/batch_build_fusion_dataset.py)** | Batch processing helper script that runs `build_fusion_dataset.py` across all round folders (`Round1`, `Round2`, `Round3`). | Directory path containing round folders | Fusion dataset CSVs for all rounds |
| **[train_fusion_model.py](file:///g:/GNSS-Accuracy-Project/src/train_fusion_model.py)** | Trains gradient-boosted ML models (XGBoost) to predict residual position errors in local ENU (East-North-Up) meters relative to Stage 1's weighted baseline using Leave-One-Round-Out cross-validation. | `fusion_dataset.csv` + `baseline_error.csv` | Model evaluation & residual error metrics |
| **[kalman_refine.py](file:///g:/GNSS-Accuracy-Project/src/kalman_refine.py)** | Applies a 6-state constant-velocity Kalman Filter across consecutive epochs on top of Stage 1's weighted average position to smooth out temporal GNSS noise. | `baseline_error.csv` | `roundN_kalman_error.csv` |
| **[build_hybrid_solution.py](file:///g:/GNSS-Accuracy-Project/src/build_hybrid_solution.py)** | Combines Stage 1's horizontal weighted average (best horizontal performance) with Stage 2's ML vertical prediction (best vertical performance) for the final 3D position solution. | `fusion_dataset.csv` + `baseline_error.csv` | `roundN_hybrid_error.csv` |
| **[diagnose_fusion_gaps.py](file:///g:/GNSS-Accuracy-Project/src/diagnose_fusion_gaps.py)** | Evaluates timestamp matching quality, missing data percentages, and dropout gaps across sources prior to model building. | Parsed CSVs | Alignment summary report |
| **[predict_blind_dataset.py](file:///g:/GNSS-Accuracy-Project/src/predict_blind_dataset.py)** | Performs model inference on unlabelled drive test datasets (where NRTK ground truth is not available). | Unlabelled round datasets | Predicted accurate positions CSV |

---

## 2. Input Columns vs Derived Output Columns (Cheat Sheet)

| Derived Column Name | Exact Raw Columns Used | From Which Receiver / Stream? | Easy Explanation |
| :--- | :--- | :--- | :--- |
| **`dt`** | `timestamp_utc` | SPP (Anchor) | Time gap (in seconds) between current row and next row. |
| **`speed_mps`** | `spp_lat`, `spp_lon`, `timestamp_utc` | SPP (Anchor) | Distance between SPP position at time $t$ and $t+1$, divided by time gap `dt`. |
| **`acceleration_mps2`** | `speed_mps`, `timestamp_utc` | Calculated from SPP | Change in `speed_mps` between time $t$ and $t+1$, divided by `dt`. |
| **`heading_deg`** | `spp_lat`, `spp_lon` | SPP (Anchor) | Compass direction (0°–360°) pointing from SPP position at time $t$ to time $t+1$. |
| **`heading_rate_dps`** | `heading_deg`, `timestamp_utc` | Calculated from SPP | How fast the car is turning (degrees per second). |
| **`d_spp_b2b_m`** | `spp_lat`, `spp_lon` AND `b2b_lat`, `b2b_lon` | SPP & B2B | Distance in meters between SPP and B2B receivers at the **same instant**. |
| **`d_spp_l5_m`** | `spp_lat`, `spp_lon` AND `l5_lat`, `l5_lon` | SPP & L5 | Distance in meters between SPP and L5 receivers at the **same instant**. |
| **`d_b2b_l5_m`** | `b2b_lat`, `b2b_lon` AND `l5_lat`, `l5_lon` | B2B & L5 | Distance in meters between B2B and L5 receivers at the **same instant**. |
| **`dv_spp_b2b_m`** | `spp_height` AND `b2b_height` | SPP & B2B | Height difference (`abs(spp_height - b2b_height)`) at the **same instant**. |
| **`dv_spp_l5_m`** | `spp_height` AND `l5_height` | SPP & L5 | Height difference (`abs(spp_height - l5_height)`) at the **same instant**. |
| **`dv_b2b_l5_m`** | `b2b_height` AND `l5_height` | B2B & L5 | Height difference (`abs(b2b_height - l5_height)`) at the **same instant**. |
| **`target_horizontal_error_m`** | `spp_lat`, `spp_lon` AND `truth_lat`, `truth_lon` | SPP & Ground Truth (NRTK) | Ground-truth error of SPP horizontal position. |
| **`target_vertical_error_m`** | `spp_height` AND `truth_height` | SPP & Ground Truth (NRTK) | Ground-truth error of SPP height (`spp_height - truth_height`). |

---

## 3. What We Give to the ML Model (Inputs) & What It Returns (Outputs)

### A. MODEL INPUTS (25 Feature Columns)
Every single row (epoch in time) passed into the model contains **25 features**:

1. **Raw Stream Coordinates**:
   - SPP: `spp_lat`, `spp_lon`, `spp_height`
   - B2B: `b2b_lat`, `b2b_lon`, `b2b_height`
   - L5: `l5_lat`, `l5_lon`, `l5_height`
2. **Stage 1 Baseline Position**:
   - `weighted_lat`, `weighted_lon`, `weighted_height`
3. **Stream Disagreement Deltas**:
   - Horizontal: `d_spp_b2b_m`, `d_spp_l5_m`, `d_b2b_l5_m`
   - Vertical: `dv_spp_b2b_m`, `dv_spp_l5_m`, `dv_b2b_l5_m`
4. **Vehicle Kinematics**:
   - `speed_mps`, `acceleration_mps2`, `heading_deg`, `heading_rate_dps`
5. **Satellite Geometry Quality**:
   - `spp_fix_quality`, `spp_num_sats`, `spp_hdop`

---

### B. MODEL OUTPUT (What it gives back)
The model does **NOT** try to guess absolute latitude/longitude from scratch (which is hard and prone to overfitting).
Instead, it returns a **Residual Position Correction in Meters**:

1. **`pred_east`**: "How many meters East (+ / -) to adjust the Stage 1 baseline."
2. **`pred_north`**: "How many meters North (+ / -) to adjust the Stage 1 baseline."
3. **`pred_up`**: "How many meters Up/Height (+ / -) to adjust the Stage 1 baseline."

*(In Stage 3 Hybrid Model, only `pred_up` is used because Stage 1 is already optimal horizontally).*

---

### C. HOW THE OUTPUT IS USED TO GET THE FINAL POSITION
We add the model's predicted meters back to the Stage 1 weighted baseline:

- **`final_lat`** = `weighted_lat` + (`pred_north` / 111,320)
- **`final_lon`** = `weighted_lon` + (`pred_east` / (111,320 × cos(`weighted_lat`)))
- **`final_height`** = `weighted_height` + `pred_up`
