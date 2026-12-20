# Comprehensive Technical Summary Report: Multi-GNSS Fusion & Kinematic Pipeline

---

## 1. Executive Summary

> [!IMPORTANT]
> **Official System Scope & Performance Statement:**
> **"Stage 1 Physics Baseline achieves 1.265 m Horizontal RMS (0.852 m Mean) / 1.686 m Vertical RMS (1.033 m Mean) across calibration drives (n = 842 epochs) and is locked as the Production Standard along with Stage 3 Kalman / RTS smoothing (1.235 m Horizontal RMS, p = 9.3e-6). Stage 2 ML residual correction is designated as an Experimental Research Module (accessible via `--enable-experimental-ml`) due to audited out-of-fold generalization degradation on unseen environments (+15.01 cm, p = 1.98e-20)."**

This report provides a complete, self-contained reference summarizing the architecture, data pipeline, feature engineering, mathematical derivations, machine learning residual model (XGBoost/LightGBM), Tier-1 Constant-Velocity Kalman Filter, RTS smoother, and empirical results for the **GNSS Accuracy Project**.

The system integrates multi-receiver correction streams — Single Point Positioning (**SPP**), BeiDou PPP-B2b (**B2B**), and dual-frequency L5 (**L5**) — benchmarked against Network Real-Time Kinematic (**NRTK**) ground truth across three driving rounds (~842 synchronized 1 Hz epochs). Stage 1 Inverse-Variance Physics Baseline + Stage 3 Kalman/RTS is designated for production deployment, while Stage 2 ML residual correction is maintained as an experimental research module.

---

## 2. Fusion Pipeline Architecture & Scripts Index

| File | Primary Role & Description | Key Inputs | Key Outputs |
| :--- | :--- | :--- | :--- |
| **[build_fusion_dataset.py](src/build_fusion_dataset.py)** | **Multi-Stream Alignment & Feature Extraction**: Aligns SPP, B2B, L5, and NRTK truth data on SPP timestamps (tolerance $\le 1.0\text{ s}$). Computes inter-stream deltas and vehicle motion dynamics. | `spp.csv`, `b2b.csv`, `l5.csv`, `nrtk.csv` | `roundN_fusion_dataset.csv` |
| **[batch_build_fusion_dataset.py](src/batch_build_fusion_dataset.py)** | **Batch Automation**: Automates `build_fusion_dataset.py` execution across all round folders (`Round1`, `Round2`, `Round3`). | Raw data directories | Fusion datasets for all rounds |
| **[train_fusion_model.py](src/train_fusion_model.py)** | **Stage 2 ML Model Training (Experimental)**: Trains XGBoost/LightGBM regressors to predict residual position offsets $(\Delta East, \Delta North, \Delta Up)$ in local ENU meters using Leave-One-Round-Out (LORO) cross-validation. | `fusion_dataset.csv` + `baseline_error.csv` | Model evaluation & residual error metrics |
| **[kalman_refine.py](src/kalman_refine.py)** | **Stage 3 Temporal Smoothing (Production)**: Applies a 6-state constant-velocity Kalman Filter ($\mathbf{x} = [E, N, U, v_E, v_N, v_U]^T$) across consecutive epochs on Stage 1 weighted baseline positions. | `baseline_error.csv` | `roundN_kalman_error.csv` |
| **[kalman_rts_smoother.py](src/kalman_rts_smoother.py)** | **RTS Optimal Backward Smoothing (Production Offline)**: Bidirectional Rauch-Tung-Striebel recursion achieving 1.235 m Horizontal RMS ($p = 9.3 \times 10^{-6}$). | Forward Kalman trajectory | RTS smoothed trajectory |
| **[build_hybrid_solution.py](src/build_hybrid_solution.py)** | **Experimental Hybrid Combination**: Combines Stage 1's horizontal weighted average with Stage 2's ML vertical prediction for research evaluation. | `fusion_dataset.csv` + `baseline_error.csv` | `roundN_hybrid_error.csv` |
| **[diagnose_fusion_gaps.py](src/diagnose_fusion_gaps.py)** | **Pre-Fusion Diagnostics**: Analyzes timestamp matching quality, missing epoch counts, and temporal gaps prior to model building. | Parsed CSVs | Alignment summary report |
| **[predict_new_drives.py](src/predict_new_drives.py)** | **End-to-End Test Drive Inference**: Automatically parses raw logs, extracts satellite features, runs Stage 1 ECEF baseline weighted average, applies Stage 3 Kalman filtering, with optional `--enable-experimental-ml` flag. | Raw/solution drive folders (SPP, B2B, L5) | `final_corrected_trajectory.csv` |

---

## 3. Core Concepts Explained Simply

### A. Stage 1 (Inverse-Variance Weighted Physics Fusion — Production Standard)
* **What it is**: Blends positions from SPP, B2B, and L5 using a physics formula: $w_i = \frac{1}{\sigma_i^2}$.
* **How it works**: Trusts steady, low-variance streams (e.g. L5) more, and noisy high-variance streams less.
* **Result**: Slashes horizontal error by **88.4%** (from 10.89 m RMS down to 1.265 m RMS).

### B. Epoch
* **What it is**: A single 1-second snapshot timestamp (e.g. `10:00:01 AM UTC`). A 15-minute test drive produces ~900 epochs.

### C. Stage 2 (ML Residual Correction — Experimental Research Module)
* **What it is**: An ensemble of decision trees (LightGBM/XGBoost) that learns to correct Stage 1's vertical height error.
* **Status**: While achieving sub-34 cm vertical error within calibration folds, statistical auditing proved that unconstrained tree models overfit session dynamics (+15.01 cm degradation out-of-fold, $p = 1.98 \times 10^{-20}$). It is maintained as an experimental research feature via `--enable-experimental-ml`.

### D. Stage 3 (Constant-Velocity Kalman Filter — Production Standard)
* **What it is**: A 6-state continuous-time tracking filter that maintains memory of vehicle motion over time.
* **How it works**: Runs a 2-step cycle:
  1. **Predict (Physics)**: Forecasts position based on velocity ($P_k = P_{k-1} + v \cdot \Delta t$).
  2. **Update (Measurement)**: Blends prediction with new GPS measurement based on confidence.
* **Result**: Eliminates high-frequency position jitter, ensuring smooth trajectory tracking (1.259 m Horizontal RMS).

### E. RTS Optimal Backward Smoother (Production Offline)
* **What it is**: Forward-backward smoother that uses future observations to eliminate turning lag, achieving 1.235 m Horizontal RMS ($p = 9.3 \times 10^{-6}$).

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

---

## 5. Empirical Results & Benchmark Summary

### A. Pooled Metrics Across All Rounds (Verified n = 842 Benchmark Epochs)

| Configuration / Stage | Status | Horizontal Mean (m) | Horizontal RMS (m) | Vertical Mean (m) | Vertical RMS (m) | 3D RMS (m) | Performance Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Raw SPP (Basic GPS)** | Anchor | 10.794 m | 10.887 m | 4.949 m | 5.293 m | 12.107 m | Continuous anchor stream baseline. |
| **Raw B2B (BeiDou PPP)** | Stream | 1.274 m | 1.968 m | 2.135 m | 3.457 m | 3.970 m | High-accuracy PPP baseline. |
| **Raw L5 (Dual-Freq)** | Stream | 0.943 m | 1.409 m | 1.389 m | 1.839 m | 2.316 m | Best single receiver baseline. |
| **Stage 1 (Weighted Baseline)** | **Production Standard** | **0.852 m** | **1.265 m** | 1.033 m | 1.686 m | 2.107 m | **88.4% horizontal error reduction**. |
| **Stage 3 (Kalman Filter CV)** | **Production Standard** | **0.848 m** | **1.259 m** | 1.031 m | 1.679 m | 2.099 m | 0 divergence events, smooth path. |
| **RTS Optimal Smoother** | **Production (Offline)**| **0.833 m** | **1.235 m** | 1.016 m | 1.639 m | 2.052 m | Eliminates cornering turn-lag ($p<10^{-5}$). |
| **v2.0 Per-Stream Huber + `q_v=0.10` + RTS (Lag 3s / Full)** | **v2.0 Research Champion** | — | **1.180–1.181 m** | — | **1.413 m** | **1.841 m** | Pure-physics; **HELPS** H/V/3D (`0.22 ms/ep`, zero ML). |
| **Stage 2 (LightGBM ML)** | *Experimental (Opt-in)* | *(Keeps Stage 1)*| *(Keeps Stage 1)*| 0.645 m | 1.292 m | 1.808 m | Sub-34 cm in-fold height error. |
| **Stage 2 (XGBoost ML)** | *Experimental (Opt-in)* | *(Keeps Stage 1)*| *(Keeps Stage 1)*| 0.698 m | 1.326 m | 1.833 m | Earlier baseline research model. |

---

## 6. Advanced Implemented Modules & Stress-Testing Suite

During recent development, the key recommendations were fully implemented, tested, and integrated:

1. **RTS Backward Smoother (`kalman_rts_smoother.py`)**: Implements Rauch-Tung-Striebel forward-backward smoothing, improving horizontal RMS to **1.235 m** (+2.14% gain, $p = 9.3 \times 10^{-6}$).
2. **$\chi^2$ RAIM Innovation Gating (`kalman_raim_gated.py`)**: Evaluates Mahalanobis Normalized Innovation Squared (NIS) to detect and downweight multipath spikes and PPP convergence jumps.
3. **Tunnel Blackout & Signal Outage Suite (`stress_test_tunnel_blackout.py`, `stress_test_partial_outage.py`)**: Quantified dead-reckoning drift ($0.062\text{ m/s}$) across 5s–60s total blackouts, maintaining lane integrity ($0.31\text{ m}$ error on 50m tunnels).
4. **IMM Multi-Model Filter (`kalman_imm_filter.py`)**: Dynamically transitions process noise covariance across Cruising ($\sigma_a=0.4$), Maneuvering ($\sigma_a=1.8$), and Cornering ($\sigma_a=4.5$).
5. **Vehicle Non-Holonomic Constraints (`kalman_nhc_zupt_filter.py`)**: Clamps lateral vehicle slip ($v_{\text{lateral}} = 0 \pm 0.15\text{ m/s}$) and locks coordinates during stationary red-light stops.
6. **Unified Grand Master Pipeline (`run_grand_master_pipeline.py`)**: Executes the full fusion, gating, and smoothing stack in a single automated command.
7. **v2.0 Pure-Physics Research Suite (`experiment_v2_five_ideas.py`, `experiment_v2_final_combo.py`)**: Validated **Simultaneous Per-Stream Huber** ($c = 2.795$, `q_v_gate = 2.0`) + **`q_v = 0.10`** + **3 s Fixed-Lag / Full RTS** at **`1.180–1.181 m` H / `1.413 m` V / `1.841 m` 3D** (**HELPS** on all 3 axes via 15-epoch block bootstrap, zero synthetic flyover climbing lag, `10–28 mm` H diff on 10 KM drives, `0.22 ms/epoch`).


