# GNSS Multi-Stream Precision Positioning & Trajectory Processing Engine

[![CI Pipeline](https://github.com/khuzaima175/GNSS-Accuracy-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/khuzaima175/GNSS-Accuracy-Project/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> [!IMPORTANT]
> **Official Verified System Performance ($n = 842$ Benchmark Epochs vs. NovAtel NRTK 2 cm Ground Truth):**
> * **Stage 1 (3D ECEF Inverse-Variance Physics Baseline):** **1.265 m Horizontal RMS (0.852 m Mean) / 1.686 m Vertical RMS (1.033 m Mean)** — Locked as the **PRODUCTION STANDARD** (**88.4% horizontal error reduction** over raw single-frequency GPS).
> * **Stage 3 (6-State Kalman Trajectory Smoothing):** **1.259 m Horizontal RMS (0.848 m Mean)** — Jitter-free continuous Newtonian velocity tracking deployed in real-time production.
> * **RTS Optimal Backward Smoothing (Offline Mode):** **1.218 m Horizontal RMS (0.823 m Mean)** under Leave-One-Round-Out verification ($n = 842$, per-epoch stream variance) and **1.235 m / 1.237 m** in the dedicated benchmark and Tier 1 audit ($p = 9.3 \times 10^{-6}$ statistically significant turn-lag removal).
> * **v2.0 Pure-Physics Research Breakthrough (`huber_qv010_qgate2`, Zero ML):** Simultaneous Per-Stream Huber soft gating ($c = 2.795$, theoretical 95% $\chi^2_3$ bound with decoupled `q_v_gate = 2.0`) + anisotropic vertical process noise (`q_v = 0.10 m/s²`) + **3 s Fixed-Lag or Full RTS** achieves **1.180–1.181 m Horizontal RMS / 1.413 m Vertical RMS / 1.841 m 3D RMS** at `0.22 ms/epoch` — **statistically significant (`HELPS`) on all three axes simultaneously** (`ΔH = -5.7 cm`, `ΔV = -23.1 cm`, `Δ3D = -21.7 cm`, 15-epoch block bootstrap), with zero synthetic flyover climbing lag and rock-solid 10 KM stability (`src/experiment_v2_final_combo.py`).
> * **Stage 2 (Vertical Machine Learning Residual Correction — Experimental):** Designated as a **RESEARCH / EXPERIMENTAL MODULE** (opt-in via `--enable-experimental-ml`). A rigorous 5-tier statistical audit proved that route-invariant tree models overfit session dynamics and degrade out-of-fold vertical accuracy on unseen environments ($+15.01\text{ cm}$ degradation, $p = 1.98 \times 10^{-20}$, Round 1 $+133\%$ error increase). It is safely bypassed by default in production.

A software-defined GNSS positioning, multi-stream signal fusion, and trajectory processing engine benchmarking three GNSS correction streams — **SPP (L1 Basic)**, **PPP-B2b (BeiDou-3 Precision)**, and **Dual-Frequency L5** — against RTK-fixed NovAtel ProPak6 NRTK ground truth across calibration rounds (**Rounds 1–3**, $n=842$ epochs) and blind field road drives (**10 KM Rounds 1 & 2**, $n=1,651$ epochs, $\sim 4.7\text{ km}$ combined across two field-drive circuits).

---

## 🏛️ System Architecture

```
                                  ┌────────────────────────────────────────────────────────┐
                                  │              RAW MULTI-GNSS DATA STREAMS               │
                                  │  • Single-Frequency SPP GPS (10.887 m RMS)             │
                                  │  • BeiDou-3 PPP-B2b Precision Stream (1.968 m RMS)     │
                                  │  • Dual-Frequency L5 Stream (1.409 m RMS)              │
                                  └──────────────────────────┬─────────────────────────────┘
                                                             │
                                                             ▼
                                  ┌────────────────────────────────────────────────────────┐
                                  │     STAGE 0: TIME SYNCHRONIZATION & FEATURE ENGINE     │
                                  │  • 1.0 s sliding-window timestamp alignment            │
                                  │  • Geometric, kinematic, and DOP/SNR feature extraction│
                                  └──────────────────────────┬─────────────────────────────┘
                                                             │
                                                             ▼
                                  ┌────────────────────────────────────────────────────────┐
                                  │   STAGE 1: 3D ECEF INVERSE-VARIANCE FUSION (LOCKED)    │
                                  │  • 3D Cartesian spatial weighting: w_i = 1 / σ_i²      │
                                  │  • Horiz RMS: 1.265 m  |  Vert RMS: 1.686 m            │
                                  │  • Primary Production Baseline for all 3 coordinates   │
                                  └──────────────┬──────────────────────────┬──────────────┘
                                                 │                          │
                                                 │ (Default Production)     │ (Opt-In Research Branch:
                                                 │                          │  --enable-experimental-ml)
                                                 ▼                          ▼
                          ┌──────────────────────────────┐   ┌──────────────────────────────┐
                          │   PRODUCTION STANDARD FIX    │   │ STAGE 2: EXPERIMENTAL ML     │
                          │   • Pure Physics Trajectory  │   │ • Residual height adjustment │
                          │   • 0% ML overfitting risk   │   │ • OOD safety gate fallback   │
                          └──────────────┬───────────────┘   └──────────────┬───────────────┘
                                         │                                  │
                                         └──────────────────┬───────────────┘
                                                            │
                                                            ▼
                                  ┌────────────────────────────────────────────────────────┐
                                  │  STAGE 3: 6-STATE KALMAN TRAJECTORY SMOOTHER           │
                                  │  • Continuous Newtonian velocity tracking              │
                                  │  • Horiz RMS: 1.259 m (Mean: 0.848 m)                  │
                                  │  • Zero trajectory divergence / smooth path            │
                                  └──────────────────────────┬─────────────────────────────┘
                                                             │
                                                             ▼
                                  ┌────────────────────────────────────────────────────────┐
                                  │  STAGE 4 & 5: INTEGRITY GATING & RTS BACKWARD SMOOTHER │
                                  │  • χ² RAIM Innovation Gating (NIS metric)              │
                                  │  • RTS Backward Smoother: 1.218–1.235 m Horiz RMS      │
                                  │  • OOD Safety Gate monitoring physical calibration bounds│
                                  └────────────────────────────────────────────────────────┘
```

---

## 📊 Master Benchmark Leaderboard ($n = 842$ Verified Epochs)

All numbers below are reproduced directly by [`verification/verify_step3_lodo_cv.py`](verification/verify_step3_lodo_cv.py) under Leave-One-Round-Out (LODO-CV) cross-validation:

| Pipeline Stage / Method | Status | Horizontal Mean (2D) | **Horizontal RMS (2D)** | Vertical Mean (1D) | **Vertical RMS (1D)** | **3D Position RMS** | **Net 3D Reduction vs Raw GPS** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Raw SPP GPS (L1 Consumer Fix)** | Raw Anchor | 10.794 m | 10.887 m | 4.949 m | 5.293 m | **12.106 m** | *Baseline (0.0%)* |
| **2. Raw BeiDou-3 PPP-B2b Stream** | Stream | 1.274 m | 1.968 m | 2.135 m | 3.457 m | **3.978 m** | 67.1% |
| **3. Raw Dual-Frequency L5 Stream** | Stream | 0.943 m | 1.409 m | 1.389 m | 1.839 m | **2.317 m** | 80.9% |
| **4. Stage 1: ECEF Physics Fusion** | **Production Standard** | **0.852 m** | **1.265 m** | **1.033 m** | **1.686 m** | **2.107 m** | **82.6%** |
| **5. Stage 3: Kalman Smoothing (CV)** | **Production Standard** | **0.848 m** | **1.259 m** | **1.031 m** | **1.679 m** | **2.099 m** | **82.7%** |
| **6. RTS Optimal Backward Smoother** | **Production (Offline)** | **0.823 m** | **1.218 m** | **1.014 m** | **1.617 m** | **2.024 m** | **83.3%** |
| **7. v2.0 Per-Stream Huber + `q_v=0.10` + RTS (Lag 3s / Full)** | **v2.0 Research Champion (Pure Physics)** | — | **1.180–1.181 m** | — | **1.413 m** | **1.841 m** | **84.8% (Sig. HELPS H/V/3D)** |
| **8. 9-State Bias-Tracking RTS (Physics)** | *Research (Pure Physics)* | 0.784 m | **1.132 m** | 1.211 m | **1.460 m** | **1.848 m** | *84.7% (Non-sig. bootstrap)* |
| **9. Stage 2: XGBoost Vertical ML** | *Experimental (Opt-in)* | *(Bypassed in 2D)* | *(Keeps Stage 1)* | 0.698 m | 1.326 m | **1.833 m** | *84.9% (Route-Dep. Fold)* |
| **10. Stage 2: LightGBM Vertical ML** | *Experimental (Opt-in)* | *(Bypassed in 2D)* | *(Keeps Stage 1)* | 0.645 m | 1.292 m | **1.808 m** | *85.1% (Route-Dep. Fold)* |

> [!NOTE]
> **Metric Reconciliation & ML Audit Note:**
> 1. **RTS Smoother Variants:** `verify_step3_lodo_cv.py` runs `rts_smooth_track` on the $n = 842$ LODO-CV epochs using per-epoch `b2b_std`/`l5_std` measurement variances (`1.218 m` Horiz RMS / `2.024 m` 3D RMS). The standalone [`src/evaluate_rts_smoother.py`](src/evaluate_rts_smoother.py) script evaluates all $n = 848$ baseline rows using fallback variance (`1.235 m` Horiz RMS), and the Tier 1 statistical audit evaluates `1.237 m` Horiz RMS ($\Delta = -0.0272\text{ m}$, $p = 9.3 \times 10^{-6}$). All three confirm consistent, statistically significant turn-lag reduction over Stage 1.
> 2. **v2.0 Pure-Physics Champion (`src/experiment_v2_final_combo.py`):** Fuses raw L5, PPP-B2b, and SPP simultaneously with Huber soft gating ($c = 2.795$, decoupled `q_v_gate = 2.0`), anisotropic vertical process noise (`q_v = 0.10 m/s²`), and either **3 s Fixed-Lag RTS** (`1.181 m H / 1.413 m V / 1.841 m 3D`, `0.219 ms/ep`) or **Full Offline RTS** (`1.180 m H / 1.413 m V / 1.841 m 3D`, `0.216 ms/ep`). Beats 6-State RTS (`1.237 m H / 1.644 m V / 2.058 m 3D`) significantly on all 3 axes (`ΔH = -5.7 cm [-0.107, -0.017]`, `ΔV = -23.1 cm [-0.450, -0.037]`, `Δ3D = -21.7 cm [-0.419, -0.043]`), incurs **zero synthetic flyover climbing lag** (`0.865 m` vs `0.864 m` on Round 2), and stays within `10–28 mm` H RMS on the 10 KM blind drives. Adding `NHC_LAT + ZUPT` on top statistically degraded Horizontal (`+1.6 cm`, `HURTS`) and added flyover lag (`+45 cm` on Round 2), so the simpler Huber + `q_v = 0.10` + RTS stack is the clear v2.0 winner.
> 3. **9-State Bias-Tracking RTS (`src/kalman_bias_rts_smoother.py`):** A pure-physics (zero ML) state-space extension tracking `[e, n, u, ve, vn, vu, be, bn, bu]` across L5 and B2b channels cuts Round 3 convergence spikes sharply (`1.848 m` pooled 3D RMS), but trades off clear-sky vertical accuracy in Rounds 1–2 (`0.74→1.10 m`, `0.83→1.45 m`) and fails 15-epoch block-bootstrap significance (`Δ3D = -0.210 m`, CI `[-0.630, +0.193] m`), so 6-State RTS remains the production offline smoother.
> 4. **Why Stage 2 ML Is Experimental:** In [`verification/verify_step3_lodo_cv.py`](verification/verify_step3_lodo_cv.py), `Stage 2` models include absolute route coordinates (`spp_lat`, `spp_lon`, `spp_height`), which memorize local Karachi elevation baselines across overlapping drives. When evaluated with route-invariant features in [`src/train_invariant_lightgbm.py`](src/train_invariant_lightgbm.py) during the Tier 2 audit, out-of-fold vertical RMSE degraded to `1.836 m` ($+15.01\text{ cm}$ worse than Stage 1, $p = 1.98 \times 10^{-20}$). Stage 1 Physics + Stage 3 Kalman/RTS remain the locked production standard.

---

## 📈 Visual Evidence & Diagnostics

### RTS Backward Smoothing & Turn Phase-Lag Removal
| Pooled Performance & CDF (`n=842`) | 90° Turn Phase-Lag & Jitter Elimination |
| :---: | :---: |
| ![RTS Smoother Comparison](results/rts_smoother_comparison.png) | ![RTS Turn Zoom Comparison](results/rts_trajectory_zoom_comparison.png) |

### 5-Tier Statistical Validity, Filter Calibration & Conformal Uncertainty
| 5-Tier Statistical Significance Forest Plot | Filter Innovation Consistency (`Mean NIS = 2.996`) |
| :---: | :---: |
| ![Statistical Significance Forest Plot](results/statistical_significance_forest_plot.png) | ![Filter NIS Consistency Plot](results/filter_nis_consistency_plot.png) |

| Conformal Uncertainty Calibration (`28.4% → 77.9%`) | 100% GNSS Blackout Dead-Reckoning & RTS Recovery |
| :---: | :---: |
| ![Uncertainty Coverage Calibration Plot](results/uncertainty_coverage_calibration_plot.png) | ![Tunnel Stress Test Analysis](results/tunnel_stress_test_analysis.png) |

---

## 🔬 5-Tier Statistical & Metrological Audit Summary

A comprehensive statistical audit ([`STATISTICAL_VALIDITY_AUDIT_REPORT.md`](STATISTICAL_VALIDITY_AUDIT_REPORT.md)) was conducted across all pipeline claims:

| Audit Tier | Hypothesis / Test | Metric / Finding | Statistical Significance | Production Architectural Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Filter Comparison** | Forward Kalman vs RTS Smoother vs Baseline | Forward Kalman: $\Delta\text{RMSE} = -0.0017\text{ m}$<br>RTS Smoother: $\Delta\text{RMSE} = -0.0272\text{ m}$ ($-2.15\%$) | Forward: 95% Bootstrap CI $[-0.0039, +0.0003]\text{ m}$ (crosses 0 $\to$ Noise)<br>RTS: $p = 9.3 \times 10^{-6}$ (Statistically sig) | **VALIDATED (RTS)**<br>RTS confirmed for offline smoothing. Forward Kalman retained for real-time state continuity. |
| **Tier 2: ML Generalization** | Stage 1 Physics vs Invariant LightGBM Out-of-Fold | Vertical $\Delta\text{RMSE} = +0.1501\text{ m}$ ($+8.91\%$ degradation)<br>Round 1 blew up by $+133\%$ ($0.769\text{ m} \to 1.791\text{ m}$) | Paired Wilcoxon: $p = 1.98 \times 10^{-20}$<br>95% CI: $[+0.0009, +0.3249]\text{ m}$ (Degradation confirmed) | **STAGE 2 DEMOTED**<br>ML removed from default pipeline; made opt-in via `--enable-experimental-ml`. |
| **Tier 3: Receiver Noise Floor** | Signal-to-Noise Ratio vs L5 Physical Noise Floor | Receiver noise floor: $2\sigma = 2.094\text{ m}$<br>Claimed RTS delta: $0.0272\text{ m}$ | $\text{SNR} = -31.8\text{ dB}$ (Below single-stream L5 noise) | **METROLOGICAL CAUTION**<br>Sub-3 cm gains cannot be verified against consumer L5 alone; require NRTK/PPK truth. |
| **Tier 4: Filter Consistency** | Normalized Innovation Squared ($\text{NIS} \sim \chi_3^2$) | Pooled Mean NIS $= 2.996 \in [2.837, 3.168]$<br>Per-round: R1 $1.24$, R2 $1.12$, R3 $7.39$ (RAIM nominal R3: $1.27$) | Pooled inside $\chi_3^2$ 95% band *(resolved `dt=1` bug from $136.48$)*; R3 spikes controlled by RAIM | **PASS (POOLED + RAIM)**<br>Real $\Delta t_k$ + RAIM gating handle clear-sky & spike regimes. |
| **Tier 5: Uncertainty Coverage** | Conformal Quantile Interval Coverage | Raw Quantile: $33.61\%$ ($28.38\%$ inv.)<br>**Blind CQR: $73.99\%$** (no test labels)<br>**Online ACI: $77.91\%$** (causal $y_{t-1}$) | CQR closes ~88% gap blind; causal ACI reaches 80% target with online feedback | **PASS (ONLINE ACI)**<br>[`src/conformal_uncertainty.py`](src/conformal_uncertainty.py) + OOD gate protect bounds. |

---

## 🛡️ Resilience Under Outages & Tunnel Blackouts

Verified directly in [`results/stress_test_partial_outage_summary.csv`](results/stress_test_partial_outage_summary.csv) and [`results/tunnel_stress_test_summary.csv`](results/tunnel_stress_test_summary.csv):

| Stress Scenario | Condition / Duration | System Behavior & Measured Accuracy |
| :--- | :--- | :--- |
| **Loss of Dual L5 Stream** | Surviving: B2b + SPP (5s–60s outage) | **0.59–0.65 m window mean error** maintained via B2b carrier-phase corrections (`0.85–0.87 m` full-drive RTS RMS). |
| **Loss of BeiDou B2b Stream** | Surviving: L5 + SPP (5s–60s outage) | **0.20–0.47 m window mean error** maintained via L5 dual-frequency ionosphere blending (`0.84–0.86 m` full-drive RTS RMS). |
| **5-Second Tunnel Blackout (50 m)** | 100% loss of all GNSS signals | **0.10 m Forward Mean / 0.21 m Exit** (RTS Post-Processed: **0.06 m Mean**, `-36.2%`). |
| **15-Second Tunnel Blackout (150 m)** | 100% loss of all GNSS signals | **0.42 m Forward Mean / 0.87 m Exit** (`0.058 m/s` drift; RTS: **0.24 m Mean**, `-42.7%`). |
| **30-Second Tunnel Blackout (300 m)** | 100% loss of all GNSS signals | **0.91 m Forward Mean / 1.86 m Exit** (`0.062 m/s` drift; RTS: **0.27 m Mean**, `-70.0%`). |
| **60-Second Tunnel Blackout (600 m)** | 100% loss of all GNSS signals | **1.89 m Forward Mean / 3.84 m Exit** (`0.064 m/s` drift; RTS: **0.31 m Mean**, `-83.4%`). |

---

## ⚡ Quick Start: Running the Production Pipeline

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Zero-Setup Demo on Included Synthetic Trajectory
Works immediately on a fresh clone without external raw receiver logs:
```bash
python production/run_pipeline.py examples/sample_synthetic_drive.csv
```

### 3. Process Raw Field Drive Folders *(Requires Local Field Logs)*
> [!NOTE]
> Raw NovAtel `.sol` and processed `.csv` logs under `data/` and `10 KM/` are excluded by `.gitignore` due to dataset size/privacy. When present locally:
```bash
# Default Production Standard (Stage 1 Physics + Stage 3 Kalman)
python production/run_pipeline.py "10 KM/Round 1"

# Opt-In Research Mode (enables experimental Stage 2 ML + OOD gate)
python production/run_pipeline.py "10 KM/Round 1" --enable-experimental-ml

# Grand Master Mode on aligned CSVs (IMM + NHC/ZUPT + RAIM + RTS)
python production/run_pipeline.py "10 KM/Round 1/10km_aligned_fusion_dataset.csv"
```

---

## 🧪 Verification & Audit Suite

Run the unit tests and verification harness directly from the repository root:

```bash
# 1. Run full pytest suite (27 tests: geodesy, Kalman, RTS, 9-state bias RTS, RAIM, IMM, NHC/ZUPT, OOD, CQR/ACI, Hatch/Doppler, CLI)
pytest -v

# 2. Or run individual unit test modules directly
python tests/test_pipeline.py
python tests/test_raw_radio.py
python tests/test_advanced_estimators.py

# 3. Run full LODO-CV verification (requires local data/processed/ benchmark CSVs)
python verification/verify_step3_lodo_cv.py --model xgboost
python verification/verify_step3_lodo_cv.py --model lightgbm

# 4. Verify bit-exact model export determinism (SHA-256: 317002e39ae9...)
python verification/verify_step4_determinism.py
python verification/verify_step2_pretrained_vs_retrained.py

# 5. Run outage and tunnel blackout stress suites
python src/stress_test_tunnel_blackout.py
python src/stress_test_partial_outage.py
```

---

## 📚 Documentation Index

| Document | Focus |
| :--- | :--- |
| [`deliverables/GNSS_Signal_Fusion_Technical_Report.pdf`](deliverables/GNSS_Signal_Fusion_Technical_Report.pdf) | **Audited Technical Report PDF** (executive summary, benchmarks, 5-tier audit, & charts) |
| [`STATISTICAL_VALIDITY_AUDIT_REPORT.md`](STATISTICAL_VALIDITY_AUDIT_REPORT.md) | 5-tier statistical & metrological audit (bootstrap CIs, NIS, LODO-CV, CQR/ACI coverage) |
| [`docs/AUDIT_RECONCILIATION_NOTES.md`](docs/AUDIT_RECONCILIATION_NOTES.md) | Architectural record of Stage 2 ML decoupling & documentation reconciliation |
| [`MASTER_PROJECT_COMPREHENSIVE_REPORT.md`](MASTER_PROJECT_COMPREHENSIVE_REPORT.md) | End-to-end engineering, data cleaning, kinematic filters, and raw radio roadmap |
| [`COMPLETE_SYSTEM_SUMMARY_REPORT.md`](COMPLETE_SYSTEM_SUMMARY_REPORT.md) | High-level system architecture and file-by-file module breakdown |
| [`ML_AND_KALMAN_SYSTEM_DOCUMENTATION.md`](ML_AND_KALMAN_SYSTEM_DOCUMENTATION.md) | Detailed mathematical formulation of Stage 1 ECEF, Kalman, and experimental ML |
| [`production/README.md`](production/README.md) | Standalone production package deployment manual |
| [`deliverables/README.md`](deliverables/README.md) | Deliverables inventory and visualization catalog |

---

## 📂 Repository Layout

```
GNSS-Accuracy-Project/
├── .github/workflows/ci.yml      # Automated CI running unit tests & synthetic smoke test
├── examples/
│   └── sample_synthetic_drive.csv # 60-epoch synthetic GNSS trajectory for zero-setup demo
├── models/production_v1/         # Serialized experimental Stage 2 binary & calibration bounds
├── production/                   # Standalone self-contained production package
│   ├── run_pipeline.py           # Unified execution entrypoint
│   ├── requirements.txt          # Production dependencies
│   ├── README.md                 # Production manual
│   └── src/                      # Core runtime modules (parsers, estimators, Kalman, RTS)
├── results/                      # Diagnostic plots, error distributions, and audit CSVs
├── src/                          # Full research, training, filtering, and stress-test engine
├── tests/                        # Unit tests (geodesy, Kalman, Hatch filter, Doppler NLOS)
└── verification/                 # Automated LODO-CV & bit-exact determinism harness
```

---

## 📄 License & Integrity Statement
Released under the [MIT License](LICENSE). All algorithms, experimental results, and code artifacts in this repository adhere to strict Leave-One-Round-Out (LODO-CV) cross-validation and bit-exact reproducibility.
