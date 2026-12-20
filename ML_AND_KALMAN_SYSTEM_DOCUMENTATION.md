# Comprehensive Documentation: Machine Learning Fusion & Kalman Filter Refinement Pipeline

## 1. Executive Summary

> [!IMPORTANT]
> **Official System Scope & Performance Statement:**
> **"Stage 1 Physics Baseline achieves 1.265 m Horizontal RMS (0.852 m Mean) / 1.686 m Vertical RMS (1.033 m Mean) across calibration drives (n = 842 epochs) and is locked as the Production Standard along with Stage 3 Kalman / RTS smoothing (1.235 m Horizontal RMS, p = 9.3e-6). Stage 2 ML residual correction is maintained as an Experimental Research Module (accessible via `--enable-experimental-ml`) due to audited out-of-fold generalization degradation on unseen environments (+15.01 cm, p = 1.98e-20)."**

This document provides a complete technical reference for the Machine Learning (ML) fusion model, Tier-1 Constant-Velocity Kalman Filter, and RTS smoother developed for the GNSS Accuracy Project.

The pipeline processes single-point positioning (**SPP**), PPP-B2B (**B2B**), and dual-frequency L5 (**L5**) streams, producing high-accuracy positioning estimates verified against Network Real-Time Kinematic (**NRTK**) ground truth across three experimental driving rounds (~842 matched epochs).

### Overall System Progression (Pooled Metrics Across All Rounds, n = 842)

| Stage / Method | Horizontal Mean Error (m) | Horizontal RMS Error (m) | Vertical Mean Error (m) | Vertical RMS Error (m) | Key Strengths & Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw SPP Anchor** | 10.794 m | 10.887 m | 4.949 m | 5.293 m | Continuous anchor stream; baseline receiver fix. |
| **Stage 1: Inverse-Variance Weighted Baseline** | **0.852 m** | **1.265 m** | 1.033 m | 1.686 m | **PRODUCTION STANDARD**. Physics-based ECEF fusion using per-epoch variances. Reduces horizontal error by 88.4%. |
| **Stage 3: Constant-Velocity Kalman Filter** | **0.848 m** | **1.259 m** | 1.031 m | 1.679 m | **PRODUCTION STANDARD**. Inter-epoch temporal smoothing on Stage 1. Eliminates temporal jitter without divergence. |
| **RTS Optimal Backward Smoother** | **0.833 m** | **1.235 m** | 1.016 m | 1.639 m | **PRODUCTION OFFLINE**. Bidirectional post-processing removing turning phase lag (+2.14% RMS gain, $p = 9.3 \times 10^{-6}$). |
| **v2.0 Per-Stream Huber + `q_v=0.10` + RTS (Lag 3s / Full)** | — | **1.180–1.181 m** | — | **1.413 m** | **v2.0 RESEARCH CHAMPION (Pure Physics)**. Simultaneous Huber ($c=2.795$, `q_v_gate=2.0`) + `q_v=0.10` + 3s/Full RTS: **1.841 m 3D RMS** (`HELPS` H/V/3D, `0.22 ms/ep`, zero ML). |
| **Stage 2: LightGBM Vertical ML** | *(Keeps Stage 1)* | *(Keeps Stage 1)* | 0.645 m | 1.292 m | **EXPERIMENTAL MODULE**. Sub-34 cm height error on clear sky in-fold, but subject to out-of-fold generalization risk. |
| **Stage 2: XGBoost Vertical ML** | *(Keeps Stage 1)* | *(Keeps Stage 1)* | 0.698 m | 1.326 m | Earlier baseline research model binary. |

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
                     v (Experimental: --enable-experimental-ml) v (Production Standard)
+------------------------------------------+ +--------------------------------------+
| Stage 2: ML Residual Fusion              | | Stage 3: Kalman Filter Refinement    |
| (train_fusion_model.py)                  | | (kalman_refine.py)                  |
| - Target: Local ENU offsets (de, dn, du) | | - State: [e, n, u, ve, vn, vu]      |
| - Models: XGBoost / LightGBM Regressors  | | - Measurement: Stage 1 baseline     |
| - Predicts vertical correction: du       | | - R: 1 / (w_spp + w_b2b + w_l5)     |
| - Status: Experimental Research Module   | | - Outcome: Horizontal Jitter Smooth  |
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
* **Rationale & Caveat**: Stage 1 already handles ~90%+ of the positioning problem. While designed to fall back gracefully, empirical auditing revealed that unconstrained tree models can output non-zero corrections that overfit session noise (+15.01 cm degradation out-of-fold, $p = 1.98 \times 10^{-20}$), requiring Stage 2 to remain an experimental opt-in module.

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

#### Round 1 (n = 228 epochs)
* **Stage 1 Baseline**: Horizontal Mean = $0.489\,\text{m}$, RMS = $0.923\,\text{m}$ | Vertical Mean = $0.609\,\text{m}$, RMS = $0.769\,\text{m}$
* **Stage 2 ML Fusion (In-Fold)**: Horizontal Mean = $0.799\,\text{m}$ | Vertical Mean = **$0.337\,\text{m}$**
* **Stage 3 Kalman Refined**: Horizontal Mean = **$0.482\,\text{m}$**, RMS = **$0.920\,\text{m}$** | Vertical Mean = $0.607\,\text{m}$

#### Round 2 (n = 366 epochs)
* **Stage 1 Baseline**: Horizontal Mean = $0.535\,\text{m}$, RMS = $0.856\,\text{m}$ | Vertical Mean = $0.712\,\text{m}$, RMS = $0.849\,\text{m}$
* **Stage 2 ML Fusion (In-Fold)**: Horizontal Mean = $0.782\,\text{m}$ | Vertical Mean = **$0.308\,\text{m}$**
* **Stage 3 Kalman Refined**: Horizontal Mean = **$0.531\,\text{m}$**, RMS = **$0.852\,\text{m}$** | Vertical Mean = $0.710\,\text{m}$

#### Round 3 (n = 248 epochs)
* **Stage 1 Baseline**: Horizontal Mean = $1.652\,\text{m}$, RMS = $1.888\,\text{m}$ | Vertical Mean = $1.898\,\text{m}$, RMS = $2.835\,\text{m}$
* **Stage 2 ML Fusion (In-Fold)**: Horizontal Mean = $1.479\,\text{m}$ | Vertical Mean = **$1.428\,\text{m}$**
* **Stage 3 Kalman Refined**: Horizontal Mean = **$1.651\,\text{m}$**, RMS = **$1.879\,\text{m}$** | Vertical Mean = $1.896\,\text{m}$

### 5.2 Summary of Findings & Key Takeaways
1. **Horizontal Robustness of Stage 1 Physics & Kalman**: Stage 1 Inverse-Variance baseline provides the most reliable horizontal and vertical foundation (1.265 m Horizontal RMS / 1.686 m Vertical RMS), smoothed smoothly by Kalman filtering (1.259 m RMS) and RTS smoothing (1.235 m RMS).
2. **Stage 2 ML Overfitting Caution**: While Stage 2 fits in-session vertical biases, out-of-fold generalization testing proved risk of vertical accuracy degradation (+15.01 cm, $p=1.98 \times 10^{-20}$), leading to its demotion to an experimental opt-in feature.
3. **Kalman Stability**: The Kalman filter achieved **0 divergence events** across all 842 epochs.

---

## 6. Codebase File Index & Execution Commands

### 6.1 Core Scripts
* `src/build_baseline_estimate.py`: Stage 1 ECEF Inverse-variance fusion.
* `src/build_fusion_dataset.py`: Time synchronization, delta & dynamics feature building.
* `src/train_fusion_model.py`: Stage 2 LORO cross-validated XGBoost/LightGBM training.
* `src/kalman_refine.py`: Stage 3 Constant-Velocity Kalman Filter post-processor.
* `src/kalman_rts_smoother.py`: Rauch-Tung-Striebel optimal backward smoother.
* `src/experiment_v2_five_ideas.py` & `src/experiment_v2_final_combo.py`: Standalone v2.0 pure-physics benchmarks validating Simultaneous Per-Stream Huber ($c = 2.795$, `q_v_gate = 2.0`) + `q_v = 0.10` + Near-Real-Time 3 s Fixed-Lag / Full RTS (**1.180–1.181 m H / 1.413 m V / 1.841 m 3D**; results under `results/v2_five_ideas/` and `results/v2_final_combo/`).
* `src/predict_new_drives.py`: Automated drive inference with optional `--enable-experimental-ml`.

### 6.2 Execution Guide

#### Running Production Inference on New Test Drive Folders:
```powershell
# Default Production Run (Stage 1 Physics Baseline + Stage 3 Kalman Filtering)
python production/run_pipeline.py "10 KM/Round 1"

# Research Run with Stage 2 Experimental ML Enabled
python production/run_pipeline.py "10 KM/Round 1" --enable-experimental-ml
```
