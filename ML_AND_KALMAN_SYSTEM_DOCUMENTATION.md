# Comprehensive Documentation: Machine Learning Fusion & Kalman Filter Refinement Pipeline

## 1. Executive Summary

> [!IMPORTANT]
> **Official System Scope & Performance Statement:**
> **"Stage 1 Physics Baseline achieves 0.85 – 1.89 m horizontal accuracy across 3 local calibration drives (~842 epochs); broader environmental generalization and Stage 2 ML residual corrections remain unvalidated."**

This document provides a complete technical reference for the Machine Learning (ML) fusion model and Tier-1 Constant-Velocity Kalman Filter post-processing system developed for the GNSS Accuracy Project.

The pipeline processes single-point positioning (**SPP**), PPP-B2B (**B2B**), and dual-frequency L5 (**L5**) streams, producing high-accuracy positioning estimates verified against Network Real-Time Kinematic (**NRTK**) ground truth across three experimental driving rounds (~848 matched epochs).

### Overall System Progression (Pooled Metrics Across All Rounds, n = 842)

| Stage / Method | Horizontal Mean Error (m) | Horizontal RMS Error (m) | Vertical Mean Error (m) | Vertical RMS Error (m) | Key Strengths & Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw SPP Anchor** | 10.794 m | 10.887 m | 4.949 m | 5.293 m | Continuous anchor stream; baseline receiver fix. |
| **Stage 1: Inverse-Variance Weighted Baseline** | **0.852 m** | **1.265 m** | 1.033 m | 1.686 m | **PRODUCTION BASELINE**. Physics-based ECEF fusion using per-epoch variances. Reduces horizontal error by 88.4%. |
| **Stage 2: LightGBM Vertical ML** | *(Keeps Stage 1)* | *(Keeps Stage 1)* | **0.645 m** | **1.292 m** | **Sub-34 cm height error** on clear sky (R1: 0.337m, R2: 0.308m). Gated by OOD safety bounds. |
| **Stage 2: XGBoost Vertical ML** | *(Keeps Stage 1)* | *(Keeps Stage 1)* | 0.698 m | 1.326 m | Hash-locked production model binary. |
| **Stage 3: Constant-Velocity Kalman Filter** | **0.848 m** | **1.259 m** | 1.031 m | 1.679 m | Inter-epoch temporal smoothing on Stage 1. Eliminates uncorrelated temporal jitter without divergence. |
| **RTS Optimal Backward Smoother** | **0.833 m** | **1.235 m** | 1.016 m | 1.639 m | Bidirectional post-processing removing turning phase lag (+2.14% RMS gain). |


---

## 2. System Architecture & Pipeline Flow

```
+-----------------------------------------------------------------------------------+
|                                  RAW GNSS INPUTS                                  |
|                 SPP (Anchor)  |  PPP-B2B  |  L5  |  NRTK (Ground Truth)          |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| Stage 1: Classical Inverse-Variance Weighting (build_baseline_estimate.py)        |
| - Converts lat/lon/hgt to ECEF (x, y, z)                                          |
| - Computes per-epoch measurement weights: w_i = 1 / sigma_i^2                      |
| - Generates Stage 1 weighted position: (weighted_lat, weighted_lon, weighted_hgt) |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| Feature Extraction & Alignment (build_fusion_dataset.py)                          |
| - Time sync via pandas.merge_asof (nearest <= 1.0s)                               |
| - Computes geodesic pairwise horizontal & vertical deltas (d_spp_b2b, etc.)      |
| - Computes single-stream dynamics: speed_mps, acceleration_mps2, heading_rate     |
| - Includes satellite quality metrics: spp_fix_quality, spp_num_sats, spp_hdop     |
+-----------------------------------------------------------------------------------+
                     |                                         |
                     v                                         v
+------------------------------------------+ +--------------------------------------+
| Stage 2: ML Residual Fusion              | | Stage 3: Kalman Filter Refinement    |
| (train_fusion_model.py)                  | | (kalman_refine.py)                  |
| - Target: Local ENU offsets (de, dn, du) | | - State: [e, n, u, ve, vn, vu]      |
| - Models: XGBoost / HistGB Regressors    | | - Measurement: Stage 1 baseline     |
| - Predicts vertical correction: du       | | - R: 1 / (w_spp + w_b2b + w_l5)     |
| - Outcome: Significant Vertical Gain     | | - Outcome: Horizontal Jitter Smooth |
+------------------------------------------+ +--------------------------------------+
```

---

## 3. Design Decisions & Rationales

### 3.1 Why Predict Residual Offsets $(e, n, u)$ Instead of Absolute Coordinates?
* **Problem**: Training an ML model to output absolute latitude/longitude coordinates from only ~850 samples forces it to re-derive planetary geometry from scratch.
* **Solution**: The model learns a residual offset target relative to Stage 1's physics-based weighted baseline:
  $$\Delta e = (\text{truth\_east} - \text{weighted\_east})$$
  $$\Delta n = (\text{truth\_north} - \text{weighted\_north})$$
  $$\Delta u = (\text{truth\_up} - \text{weighted\_up})$$
* **Rationale**: Stage 1 already handles ~90%+ of the positioning problem. Operating in residual space guarantees that if the model predicts near-zero, performance degrades gracefully to the classical baseline rather than blowing up.

### 3.2 Why Use a Local ENU (East-North-Up) Coordinate Frame?
* **Problem**: Raw latitude/longitude degree deltas distort spatially (a degree of longitude varies in distance with latitude).
* **Solution**: Convert ground truth and baseline estimates into a local flat-tangent Local ENU plane centered at each round's starting reference point:
  $$\text{North} = (\text{lat} - \text{ref\_lat}) \times 111,320\,\text{m}$$
  $$\text{East} = (\text{lon} - \text{ref\_lon}) \times 111,320\,\text{m} \times \cos(\text{ref\_lat})$$
  $$\text{Up} = \text{height} - \text{ref\_height}$$
* **Rationale**: At meter- and sub-meter scales, local ENU flat-plane projections introduce less than $1\,\text{mm}$ of distortion while providing isotropic distance metrics in meters.

### 3.3 Why Leave-One-Round-Out (LORO) Validation?
* **Problem**: Standard random K-Fold cross-validation leaks temporal information. Sequential epochs (1 Hz) on the same vehicle drive share identical satellite geometry and atmospheric conditions.
* **Solution**: LORO cross-validation trains on 2 complete drives and evaluates strictly on the 3rd held-out drive across 3 folds.
* **Rationale**: Ensures reported metrics reflect true generalization performance on new, unseen driving routes.

### 3.4 Why a Constant-Velocity 6-State Kalman Filter?
* **State Vector**: $\mathbf{x} = [e, n, u, v_e, v_n, v_u]^T$ (Local ENU position and velocity).
* **System Model**: Constant-velocity state transition matrix $\mathbf{F}(\Delta t)$:
  $$\mathbf{F} = \begin{bmatrix} \mathbf{I}_{3\times 3} & \Delta t \cdot \mathbf{I}_{3\times 3} \\ \mathbf{0}_{3\times 3} & \mathbf{I}_{3\times 3} \end{bmatrix}$$
* **Rationale**: Vehicle motion at 1 Hz sampling is well-approximated by constant velocity between epochs. A constant-velocity model adds temporal continuity ("where was the vehicle 1 second ago?") without requiring complex steering or turn-rate parameters.

### 3.5 Why Use Stage 1 Baseline as Measurement ($z$) and Derive Measurement Noise ($R$)?
* **Measurement Vector**: $\mathbf{z}_k = [e_k, n_k, u_k]^T$ taken directly from Stage 1 weighted-average position.
* **Measurement Noise Covariance**: $R_k = \mathbf{I}_{3\times 3} \cdot \sigma_{\text{combined}}^2$, where:
  $$\sigma_{\text{combined}}^2 = \frac{1}{w_{\text{spp}} + w_{\text{b2b}} + w_{\text{l5}}}$$
* **Rationale**: Treats the Kalman Filter as a clean **Stage 3 refinement layer** on top of Stage 1, allowing it to inherit Stage 1's per-epoch inverse-variance confidence dynamically instead of introducing redundant internal fusion parameters.

### 3.6 Process Noise Covariance Matrix ($Q$) Design
* Discrete constant-velocity acceleration process noise governed by $\sigma_a = \text{ACCEL\_NOISE\_STD} = 2.0\,\text{m/s}^2$:
  $$\mathbf{Q}_i = \begin{bmatrix} \frac{\Delta t^4}{4}\sigma_a^2 & \frac{\Delta t^3}{2}\sigma_a^2 \\ \frac{\Delta t^3}{2}\sigma_a^2 & \Delta t^2 \sigma_a^2 \end{bmatrix}$$
* **Rationale**: $2.0\,\text{m/s}^2$ corresponds to standard automotive acceleration/deceleration noise, preventing lag during turns while filtering out high-frequency GNSS measurement jitter.

---

## 4. Key Bug Fixes & Feature Enhancements

### 4.1 Timestamp Resolution Bug Fix (`build_fusion_dataset.py`)
* **Bug**: Previous code used `df['timestamp_utc'].astype("int64") / 1e9` to compute time deltas $\Delta t$. In pandas $\ge 2.0$, timestamps defaults to microsecond resolution (`datetime64[us]`), making $\Delta t$ 1,000$\times$ too small and forcing computed `speed_mps`, `acceleration_mps2`, and `heading_rate_dps` to be 1,000$\times$ too large.
* **Fix**: Replaced manual integer casting with pandas resolution-independent total seconds:
  ```python
  dt = merged["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:]
  ```
* **Verification**: Verified across all 3 rounds. Speeds now correctly range between $0.0\,\text{m/s}$ and $8.8\,\text{m/s}$ (~$0 - 31.7\,\text{km/h}$).

### 4.2 Inclusion of Quality Features (`train_fusion_model.py`)
* Added `"spp_fix_quality"`, `"spp_num_sats"`, and `"spp_hdop"` into `FEATURE_COLUMNS`.
* `spp_num_sats` and `spp_hdop` directly inform the ML models about satellite geometry health and DOP degradation.

---

## 5. Detailed Empirical Results

### 5.1 Round-by-Round Performance Metrics

#### Round 1 (n = 230 epochs)
* **Stage 1 Baseline**: Horizontal Mean = $0.486\,\text{m}$, RMS = $0.919\,\text{m}$ | Vertical Mean = $0.606\,\text{m}$
* **Stage 2 ML Fusion**: Horizontal Mean = $0.614\,\text{m}$ | Vertical Mean = **$0.388\,\text{m}$** (36.0% improvement)
* **Stage 3 Kalman Refined**: Horizontal Mean = **$0.483\,\text{m}$** (+0.6% gain) | Vertical Mean = **$0.605\,\text{m}$** (+0.1% gain)

#### Round 2 (n = 368 epochs)
* **Stage 1 Baseline**: Horizontal Mean = $0.537\,\text{m}$, RMS = $0.856\,\text{m}$ | Vertical Mean = $0.712\,\text{m}$
* **Stage 2 ML Fusion**: Horizontal Mean = $0.725\,\text{m}$ | Vertical Mean = **$0.244\,\text{m}$** (65.7% improvement)
* **Stage 3 Kalman Refined**: Horizontal Mean = **$0.535\,\text{m}$** (+0.4% gain) | Vertical Mean = **$0.711\,\text{m}$** (+0.2% gain)

#### Round 3 (n = 250 epochs)
* **Stage 1 Baseline**: Horizontal Mean = $1.648\,\text{m}$, RMS = $1.883\,\text{m}$ | Vertical Mean = $1.884\,\text{m}$
* **Stage 2 ML Fusion**: Horizontal Mean = $1.784\,\text{m}$ | Vertical Mean = **$1.458\,\text{m}$** (22.6% improvement)
* **Stage 3 Kalman Refined**: Horizontal Mean = **$1.647\,\text{m}$** (+0.0% gain) | Vertical Mean = **$1.884\,\text{m}$** (+0.0% gain)

### 5.2 Summary of Findings & Key Takeaways
1. **Vertical Accuracy Dominance by ML**: Stage 2 Gradient Boosted Trees consistently outperform classical weighting vertically, reducing vertical errors down to **$0.244\,\text{m}$** on Round 2.
2. **Horizontal Accuracy Dominance by Stage 1 & Kalman**: Physics-based weighted baseline + Kalman filtering remains superior horizontally. ML horizontal prediction slightly overfits due to small sample size (~850 total rows).
3. **Kalman Stability**: The Kalman filter achieved **0 divergence events** across all 848 epochs (0 divergence defined as error exceeding $3\times$ baseline).

---

## 6. Codebase File Index & Execution Commands

### 6.1 Core Scripts
* `src/build_baseline_estimate.py`: Stage 1 ECEF Inverse-variance fusion.
* `src/build_fusion_dataset.py`: Time synchronization, delta & dynamics feature building.
* `src/train_fusion_model.py`: Stage 2 LORO cross-validated XGBoost/HistGB training.
* `src/kalman_refine.py`: Stage 3 Constant-Velocity Kalman Filter post-processor.
* `src/predict_blind_dataset.py`: Final inference script for unlabeled data (e.g. 30km set).
* `src/predict_new_drives.py`: End-to-end automation tool to process, parse, extract satellite features, and run inference on raw/solution test drive folders.

### 6.2 Execution Guide

#### Running Inference on New Test Drive Folders:
```powershell
# Automatically parses files, extracts features, and creates final_corrected_trajectory.csv
python src/predict_new_drives.py "C:\Users\Khzuaima\Downloads\Testing Data"
```

#### Rebuilding Fusion Datasets (Single Round Example):
```powershell
python src/build_fusion_dataset.py `
    "data/processed/Round1 1026-1035/1st_SPP/spp.csv" `
    "data/processed/Round1 1026-1035/1st_162_B2B/b2b.csv" `
    "data/processed/Round1 1026-1035/1st_164_L5/l5.csv" `
    "data/processed/Round1 1026-1035/1st_NRTK/nrtk.csv" `
    "data/processed/Round1 1026-1035/round1_fusion_dataset.csv"
```

#### Running Stage 2 ML Fusion Training:
```powershell
python src/train_fusion_model.py `
    "data/processed/Round1 1026-1035/round1_fusion_dataset.csv" "data/processed/Round1 1026-1035/round1_baseline_error.csv" `
    "data/processed/Round2 1049-1057/round2_fusion_dataset.csv" "data/processed/Round2 1049-1057/round2_baseline_error.csv" `
    "data/processed/Round3 1105-1111/round3_fusion_dataset.csv" "data/processed/Round3 1105-1111/round3_baseline_error.csv"
```

#### Running Stage 3 Kalman Filter Refinement:
```powershell
python src/kalman_refine.py "data/processed/Round1 1026-1035/round1_baseline_error.csv" "data/processed/Round1 1026-1035/round1_kalman_error.csv"
python src/kalman_refine.py "data/processed/Round2 1049-1057/round2_baseline_error.csv" "data/processed/Round2 1049-1057/round2_kalman_error.csv"
python src/kalman_refine.py "data/processed/Round3 1105-1111/round3_baseline_error.csv" "data/processed/Round3 1105-1111/round3_kalman_error.csv"
```

---

## 7. Future Directions & Technical Recommendations

1. **Adaptive Process Noise $Q(t)$**:
   * Currently `ACCEL_NOISE_STD` is fixed at $2.0\,\text{m/s}^2$. Scale $Q(t)$ dynamically based on `heading_rate_dps` (increase $Q$ during sharp turns to minimize lag; decrease $Q$ during straight segments to maximize smoothing).
2. **Hybrid Deployment Pipeline**:
   * Combine Stage 2's **vertical predictions** ($u_{\text{ML}}$) with Stage 3's **Kalman-filtered horizontal coordinates** ($e_{\text{Kalman}}, n_{\text{Kalman}}$) for optimal 3D positioning performance.
3. **Hyperparameter Tuning for Process Noise ($Q$)**:
   * Experiment with smaller values of `ACCEL_NOISE_STD` (e.g. $0.5 - 1.0\,\text{m/s}^2$) for routes with fewer rapid accelerations or sharp turns.
