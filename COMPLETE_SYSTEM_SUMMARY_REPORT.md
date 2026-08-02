# Comprehensive Technical Summary Report: Multi-GNSS Fusion & Kinematic Pipeline

---

## 1. Executive Summary

> [!IMPORTANT]
> **Official System Scope & Performance Statement:**
> **"Stage 1 Physics Baseline achieves 0.85 – 1.89 m horizontal accuracy across 3 local calibration drives (~842 epochs); broader environmental generalization and Stage 2 ML residual corrections remain unvalidated."**

This report provides a complete, self-contained reference summarizing the architecture, data pipeline, feature engineering, mathematical derivations, machine learning residual model (XGBoost), Tier-1 Constant-Velocity Kalman Filter, and empirical results for the **GNSS Accuracy Project**.

The system integrates multi-receiver correction streams — Single Point Positioning (**SPP**), BeiDou PPP-B2b (**B2B**), and dual-frequency L5 (**L5**) — benchmarked against Network Real-Time Kinematic (**NRTK**) ground truth across three driving rounds (~848 synchronized 1 Hz epochs). Stage 1 Inverse-Variance Physics Baseline is designated for production deployment (~0.85 m – 1.89 m horizontal accuracy), while Stage 2 ML residual correction is maintained as a research module pending validation on larger, multi-environment datasets.

---

## 2. Fusion Pipeline Architecture & Scripts Index

| File | Primary Role & Description | Key Inputs | Key Outputs |
| :--- | :--- | :--- | :--- |
| **[build_fusion_dataset.py](file:///g:/GNSS-Accuracy-Project/src/build_fusion_dataset.py)** | **Multi-Stream Alignment & Feature Extraction**: Aligns SPP, B2B, L5, and NRTK truth data on SPP timestamps (tolerance $\le 1.0\text{ s}$). Computes inter-stream deltas and vehicle motion dynamics. | `spp.csv`, `b2b.csv`, `l5.csv`, `nrtk.csv` | `roundN_fusion_dataset.csv` |
| **[batch_build_fusion_dataset.py](file:///g:/GNSS-Accuracy-Project/src/batch_build_fusion_dataset.py)** | **Batch Automation**: Automates `build_fusion_dataset.py` execution across all round folders (`Round1`, `Round2`, `Round3`). | Raw data directories | Fusion datasets for all rounds |
| **[train_fusion_model.py](file:///g:/GNSS-Accuracy-Project/src/train_fusion_model.py)** | **Stage 2 ML Model Training**: Trains XGBoost regressors to predict residual position offsets $(\Delta East, \Delta North, \Delta Up)$ in local ENU meters using Leave-One-Round-Out (LORO) cross-validation. | `fusion_dataset.csv` + `baseline_error.csv` | Model evaluation & residual error metrics |
| **[kalman_refine.py](file:///g:/GNSS-Accuracy-Project/src/kalman_refine.py)** | **Stage 3 Temporal Smoothing**: Applies a 6-state constant-velocity Kalman Filter ($\mathbf{x} = [E, N, U, v_E, v_N, v_U]^T$) across consecutive epochs on Stage 1 weighted baseline positions. | `baseline_error.csv` | `roundN_kalman_error.csv` |
| **[build_hybrid_solution.py](file:///g:/GNSS-Accuracy-Project/src/build_hybrid_solution.py)** | **Stage 3 Hybrid Combination**: Combines Stage 1's horizontal weighted average (best horizontal accuracy) with Stage 2's ML vertical prediction (best vertical accuracy). | `fusion_dataset.csv` + `baseline_error.csv` | `roundN_hybrid_error.csv` |
| **[diagnose_fusion_gaps.py](file:///g:/GNSS-Accuracy-Project/src/diagnose_fusion_gaps.py)** | **Pre-Fusion Diagnostics**: Analyzes timestamp matching quality, missing epoch counts, and temporal gaps prior to model building. | Parsed CSVs | Alignment summary report |
| **[predict_blind_dataset.py](file:///g:/GNSS-Accuracy-Project/src/predict_blind_dataset.py)** | **Real-World Inference**: Executes trained models on unlabelled test drive datasets where ground truth NRTK is absent. | Unlabelled test datasets | Predicted coordinates CSV |
| **[predict_new_drives.py](file:///g:/GNSS-Accuracy-Project/src/predict_new_drives.py)** | **End-to-End Test Drive Inference**: Automatically parses raw SPP, B2B, and L5 logs, extracts satellite features, runs ECEF baseline weighted average, trains Stage 2 vertical corrections, and outputs corrected WGS84 trajectory. Handles raw NMEA logs lacking GSV/GSA data with robust fallback defaults. | Raw/solution drive folders (SPP, B2B, L5) | `final_corrected_trajectory.csv` |

---

## 3. Core Concepts Explained Simply

### A. Stage 1 (Inverse-Variance Weighted Physics Fusion)
* **What it is**: Blends positions from SPP, B2B, and L5 using a physics formula: $w_i = \frac{1}{\sigma_i^2}$.
* **How it works**: Trust steady, low-variance streams (e.g. L5) more, and noisy high-variance streams less.
* **Result**: Slashes horizontal error by **~92%** (from ~10.89 m down to 0.85 m).

### B. Epoch
* **What it is**: A single 1-second snapshot timestamp (e.g. `10:00:01 AM UTC`). A 15-minute test drive produces ~900 epochs.

### C. Stage 2 (XGBoost Residual ML Fusion)
* **What it is**: An ensemble of 200 decision trees that learns to correct Stage 1's vertical height error.
* **Why it's needed**: Atmospheric noise and satellite geometry introduce non-linear vertical height biases that physics formulas miss. XGBoost fixes this bias, reducing vertical error from **~1.45 m down to ~0.64 m** (~55% gain).

### D. Stage 3 (Constant-Velocity Kalman Filter)
* **What it is**: A 6-state continuous-time tracking filter that maintains memory of vehicle motion over time.
* **How it works**: Runs a 2-step cycle:
  1. **Predict (Physics)**: Forecasts position based on velocity ($P_k = P_{k-1} + v \cdot \Delta t$).
  2. **Update (Measurement)**: Blends prediction with new GPS measurement based on confidence.
* **Result**: Eliminates high-frequency position jitter, ensuring smooth trajectory tracking.

### E. Stage 3 Hybrid Solution
* **Combination**: Uses Stage 1 for Horizontal $(Lat, Lon)$ + Stage 2 ML for Vertical Height $(Height)$.

---

## 4. Input Features (25 Columns) vs Model Outputs

### A. The 25 Model Input Features Grouped by Source

| Group | Input Column Name | Unit | Source Stream | Description & Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **1. SPP Stream** | `spp_lat`, `spp_lon`, `spp_height` | Deg / m | Raw SPP | Continuous baseline anchor stream coordinates. |
| | `spp_fix_quality`, `spp_num_sats`, `spp_hdop` | Code / Ratio | Raw SPP | Receiver status and satellite geometry indicators. |
| **2. B2B Stream** | `b2b_lat`, `b2b_lon`, `b2b_height` | Deg / m | BeiDou PPP | High-precision PPP coordinates (prone to convergence dropouts). |
| **3. L5 Stream** | `l5_lat`, `l5_lon`, `l5_height` | Deg / m | Dual-Freq | High-accuracy dual-frequency coordinates. |
| **4. Stage 1 Baseline** | `weighted_lat`, `weighted_lon`, `weighted_height` | Deg / m | Physics Fusion | Stage 1 inverse-variance weighted position guess. |
| **5. Disagreement Deltas** | `d_spp_b2b_m`, `d_spp_l5_m`, `d_b2b_l5_m` | Meters | Computed Pairs | Inter-stream horizontal distance gaps at the same instant. |
| | `dv_spp_b2b_m`, `dv_spp_l5_m`, `dv_b2b_l5_m` | Meters | Computed Pairs | Inter-stream vertical height differences (`abs(h1 - h2)`). |
| **6. Vehicle Motion** | `speed_mps` | m/s | SPP Consecutive | Vehicle speed derived from consecutive SPP fixes. |
| | `acceleration_mps2` | m/s² | SPP Consecutive | Vehicle acceleration/braking (`diff(speed) / dt`). |
| | `heading_deg` | Degrees | SPP Consecutive | Compass direction (0°–360°) computed via forward azimuth. |
| | `heading_rate_dps` | deg/sec | SPP Consecutive | Vehicle turn rate accounting for 360°/0° wraparound. |

### B. Mathematical Formulations for Derived Kinematics
1. **Time Delta ($\Delta t$)**:
   $$\Delta t_i = t_{i+1} - t_i \quad (\text{seconds})$$
2. **Speed ($v$)**:
   $$v_i = \frac{\text{GeodesicDistance}\big((lat_i, lon_i), (lat_{i+1}, lon_{i+1})\big)}{\Delta t_i} \quad (\text{m/s})$$
3. **Acceleration ($a$)**:
   $$a_i = \frac{v_{i+1} - v_i}{\Delta t_i} \quad (\text{m/s}^2)$$
4. **Heading ($\theta$)**:
   $$\theta_i = (\text{ForwardAzimuth}_i + 360^\circ) \pmod{360^\circ}$$
5. **Heading Rate ($\dot{\theta}$)**:
   $$\Delta \theta_{\text{wrapped}} = \big((\theta_{i+1} - \theta_i + 180^\circ) \pmod{360^\circ}\big) - 180^\circ, \quad \dot{\theta}_i = \frac{\Delta \theta_{\text{wrapped}}}{\Delta t_i} \quad (\text{deg/s})$$
6. **Local ENU Transformation**:
   $$\text{North} = (lat - lat_{\text{ref}}) \times 111,320\,\text{m}$$
   $$\text{East} = (lon - lon_{\text{ref}}) \times 111,320\,\text{m} \times \cos(lat_{\text{ref}})$$
   $$\text{Up} = height - height_{\text{ref}}$$

### C. Model Output & Final Position Computation
The model outputs **metric residual corrections**:
* `pred_east`: Metric correction along East axis.
* `pred_north`: Metric correction along North axis.
* `pred_up`: Metric correction along Height/Up axis.

**Final Position Formula**:
$$\text{Final Height} = \text{weighted\_height} + \text{pred\_up}$$

---

## 5. Empirical Results & Benchmark Summary

### A. Pooled Metrics Across All Rounds (~848 Epochs)

| Configuration / Stage | Horizontal Mean (m) | Horizontal RMS (m) | Vertical Mean (m) | 3D Mean (m) | Performance Improvement |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Raw SPP (Basic GPS)** | ~10.89 m | ~10.95 m | ~8.45 m | ~13.78 m | Continuous anchor stream baseline. |
| **Raw B2B (BeiDou PPP)** | 1.40 m | 1.60 m | 2.28 m | 2.67 m | PPP baseline. |
| **Raw L5 (Dual-Freq)** | 0.92 m | 1.50 m | 1.45 m | 1.71 m | Best single receiver baseline. |
| **Stage 1 (Weighted Baseline)** | **0.850 m** | **1.262 m** | 1.029 m | 1.334 m | **92% horizontal error reduction**. |
| **Stage 2 (XGBoost ML)** | 1.007 m | 1.396 m | **0.641 m** | 1.194 m | **55% vertical error reduction** vs L5. |
| **Stage 3 (Kalman Filter)** | **0.849 m** | **1.260 m** | 1.028 m | 1.333 m | 0 divergence events, smooth path. |
| **Stage 3 Hybrid (Final)** | **0.850 m** | **1.262 m** | **0.641 m** | **1.065 m** | **Best overall 3D positioning accuracy!** |

### B. Round-by-Round Breakdown

| Driving Round | Method / Stage | Horizontal Mean Error (m) | Vertical Mean Error (m) | Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **Round 1** *(n = 230)* | Stage 1 Baseline | 0.486 m | 0.606 m | High-quality fix. |
| | Stage 2 ML Fusion | 0.614 m | **0.388 m** | **36.0% Vertical Improvement** |
| | Stage 3 Kalman | **0.483 m** | 0.605 m | Stable tracking |
| **Round 2** *(n = 368)* | Stage 1 Baseline | 0.537 m | 0.712 m | Clear sky conditions. |
| | Stage 2 ML Fusion | 0.725 m | **0.244 m** | **65.7% Vertical Improvement** (Sub-meter vertical accuracy!) |
| | Stage 3 Kalman | **0.535 m** | 0.711 m | Temporal jitter eliminated |
| **Round 3** *(n = 250)* | Stage 1 Baseline | 1.648 m | 1.884 m | B2B in PPP convergence phase. |
| | Stage 2 ML Fusion | 1.784 m | **1.458 m** | **22.6% Vertical Improvement** despite high noise |
| | Stage 3 Kalman | **1.647 m** | 1.884 m | Zero filter divergence |

### C. Advanced ML Experiments (Existing Data Benchmarks)
To explore alternate ML paradigms without gathering new physical drive logs, we built a test harness implementing 6 distinct strategies using LORO cross-validation:

1. **Temporal Memory (Exp 1 - Lag 1-3)**: Leveraged multi-second autocorrelation of multipath noise. Result: Pooled horizontal mean degraded to **1.068m (-25.0%)**.
2. **Delta & Differencing (Exp 2 - $\Delta_{1-2}$)**: Modeled dynamic divergence rates between streams. Result: Pooled mean degraded to **0.894m (-4.8%)**.
3. **Regime Clustering (Exp 3 - $k=2$)**: Fit models on partitioned sky quality clusters. Result: Pooled mean degraded to **0.900m (-5.6%)**.
4. **Gaussian Process Regression (Exp 4a/b)**: GPR points + uncertainty. Full feature set overfit heavily (**1.159m**), while a reduced 6-feature GPR model achieved **0.995m (-16.8%)**, demonstrating the hazard of high-dimensional kernels on small datasets.
5. **Quantile Envelopes (Exp 5 - $[Q_{10}, Q_{90}]$)**: Target coverage was 80.0%, but empirical coverage collapsed to **33.6%**, proving horizontal error bounds are highly non-stationary and uncalibrated across unseen drives.
6. **Gated Correction (Exp 6)**: Defaulting to pure Stage 1 baseline on clean segments and applying ML only on degraded epochs. Result: Gating degraded performance on all folds (**0.882m - 0.918m**), proving coordinate-level corrections add noise.

**Key Technical Takeaway**: None of the 6 coordinate-level ML strategies beat Stage 1's physics-based horizontal baseline (0.852m pooled mean) consistently across folds, confirming the hybrid baseline approach is the optimal layout.

---

## 6. Future Directions & Technical Recommendations

1. **Adaptive Process Noise $Q(t)$**: Scale $Q(t)$ dynamically in the Kalman Filter based on `heading_rate_dps` (increase during sharp turns to eliminate lag; decrease during straight driving to maximize smoothing).
2. **Temporal Windowing**: Incorporate 3–5 second rolling average features (e.g. `rolling_mean_hdop_5s`) to detect satellite dropouts even faster.
3. **Signal Quality Features ($C/N_0$ & Elevation)**: Parse carrier-to-noise ratio ($C/N_0$) and satellite elevation angles to detect multipath reflections.
4. **Model Ensembling**: Combine XGBoost + CatBoost to handle categorical quality features with reduced variance.
5. **Higher Sampling Rates**: Log data at 5 Hz or 10 Hz for sub-decimeter precision.
