# Engineering Architectural Record: 5-Tier Audit & Production Decoupling Notes

**Date:** August 2026  
**Document ID:** `docs/AUDIT_RECONCILIATION_NOTES.md`  
**Branch Reference:** `refactor/audit-reconciliation-and-ml-decoupling`  

---

## 1. Context & Motivation

Earlier documentation and pipeline scripts claimed that Stage 2 Gradient-Boosted Trees (LightGBM / XGBoost) represented a production-ready vertical accuracy upgrade (*"LightGBM Winner 🏆"*), reducing vertical error down to ~0.56 m.

A comprehensive, mathematically rigorous 5-Tier Statistical and Metrological Audit ([`STATISTICAL_VALIDITY_AUDIT_REPORT.md`](../STATISTICAL_VALIDITY_AUDIT_REPORT.md)) revealed critical failure modes when unconstrained tree models were evaluated on unseen driving rounds:

1. **Tier 1 (Filter Performance)**: Forward Kalman filter yielded $\Delta\text{RMSE} = -0.0017\text{ m}$ (95% bootstrap CI $[-0.0039, +0.0003]\text{ m}$, crosses zero $\to$ statistical noise). In contrast, the Rauch-Tung-Striebel (RTS) bidirectional smoother achieved $\Delta\text{RMSE} = -0.0272\text{ m}$ ($-2.15\%$, $p = 9.3 \times 10^{-6}$, statistically significant).
2. **Tier 2 (ML Out-of-Fold Generalization)**: Leave-One-Drive-Out CV showed that route-invariant Stage 2 LightGBM actually **degraded** vertical accuracy out-of-fold by $+15.01\text{ cm}$ ($+8.91\%$, $p = 1.98 \times 10^{-20}$). On Round 1, vertical RMSE blew up by $+133\%$ ($0.769\text{ m} \to 1.791\text{ m}$) because the trees overfit the specific satellite geometry and noise profiles of Rounds 2 and 3.
3. **Tier 3 (Physical Noise Floor)**: Dual-frequency L5 $2\sigma$ noise floor is $2.094\text{ m}$. Sub-3 cm claims on single-stream data cannot be resolved above the measurement noise floor ($\text{SNR} = -31.8\text{ dB}$).
4. **Tier 4 (Filter Innovation Consistency)**: The initial audit script hard-coded `dt = 1.0 s` across logging gaps, producing an artificial Mean NIS of $136.48$. Evaluating the production filter with real timestamp deltas (`dt_arr`) yields pooled **Mean NIS $= 2.9964$** inside the 95% $\chi_3^2$ band $[2.8368, 3.1677]$ (**PASS pooled**; per-round: R1 $1.236$, R2 $1.117$, R3 $7.388$ heavy-tailed B2b jumps, reduced to $1.27$ nominal with RAIM gating).
5. **Tier 5 (Uncertainty Coverage)**: Raw uncalibrated quantile intervals covered only $33.61\%$ ($28.38\%$ invariant) at 80% nominal target. Implementing Conformalized Quantile Regression (`src/conformal_uncertainty.py`) raised **Blind Cross-Round CQR** to **$73.99\%$** (zero test labels) and strictly causal **Online ACI** to **$77.91\%$** (**PASS**; requires causal $y_{t-1}$ error feedback).

---

## 2. Architectural Decisions & Code Refactoring (Phase A)

To eliminate the risk of deploying an overfitted model that degrades accuracy on new routes, the pipeline architecture was refactored:

1. **Default Production Standard Locked**:
   - **Horizontal**: Stage 1 Inverse-Variance ECEF Physics ($1.265\text{ m}$ RMS) + Stage 3 Constant-Velocity Kalman Filter ($1.259\text{ m}$ RMS) or RTS Smoother ($1.235\text{ m}$ RMS, $p = 9.3 \times 10^{-6}$).
   - **Vertical**: Stage 1 Inverse-Variance ECEF Physics Baseline ($1.686\text{ m}$ RMS / $1.033\text{ m}$ Mean).
   - **Execution**: The default execution path in `production/run_pipeline.py`, `production/src/predict_new_drives.py`, and `src/run_grand_master_pipeline.py` preserves Stage 1 Physics Height (`df["hybrid_height"] = w_h`) and bypasses ML inference.

2. **Stage 2 Demoted to Opt-In Research Module**:
   - Added `--enable-experimental-ml` CLI flag.
   - When passed, prints an explicit calibrated warning regarding out-of-fold generalization risks and enables the ML residual model with OOD safety gating.

---

## 3. Verified Benchmark Numbers (n = 842 Epochs)

| Stage / Method | Horizontal Mean (m) | Horizontal RMS (m) | Vertical Mean (m) | Vertical RMS (m) | 3D RMS (m) | Statistical Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Raw SPP (Basic GPS)** | 10.794 m | 10.887 m | 4.949 m | 5.293 m | 12.107 m | Anchor Baseline |
| **Raw B2B (BeiDou PPP)** | 1.274 m | 1.968 m | 2.135 m | 3.457 m | 3.970 m | High-precision PPP |
| **Raw L5 (Dual-Freq)** | 0.943 m | 1.409 m | 1.389 m | 1.839 m | 2.316 m | Best standalone receiver |
| **Stage 1 (Weighted Baseline)** | **0.852 m** | **1.265 m** | 1.033 m | 1.686 m | 2.107 m | **Production Standard** |
| **Stage 3 (Kalman Filter CV)** | **0.848 m** | **1.259 m** | 1.031 m | 1.679 m | 2.099 m | **Production Standard** |
| **RTS Optimal Smoother** | **0.833 m** | **1.235 m** | 1.016 m | 1.639 m | 2.052 m | **Production Offline ($p=9.3\times 10^{-6}$)** |
| **v2.0 Per-Stream Huber + `q_v=0.10` + RTS (Lag 3s / Full)** | — | **1.180–1.181 m** | — | **1.413 m** | **1.841 m** | **v2.0 Research Champion (Pure Physics; HELPS H/V/3D)** |
| **Stage 2 (LightGBM ML)** | *(Keeps Stage 1)*| *(Keeps Stage 1)*| 0.645 m | 1.292 m | 1.808 m | *Experimental (`--enable-experimental-ml`)* |
| **Stage 2 (XGBoost ML)** | *(Keeps Stage 1)*| *(Keeps Stage 1)*| 0.698 m | 1.326 m | 1.833 m | *Experimental (`--enable-experimental-ml`)* |

---

## 4. Documentation Reconciliation Summary (Phase B)

Across 9 markdown files in the repository, all contradictory claims have been eliminated and aligned with the audited findings:
- [`README.md`](../README.md)
- [`production/README.md`](../production/README.md)
- [`deliverables/README.md`](../deliverables/README.md)
- [`PROJECT_EXPLAINER.md`](../PROJECT_EXPLAINER.md)
- [`COMPLETE_SYSTEM_SUMMARY_REPORT.md`](../COMPLETE_SYSTEM_SUMMARY_REPORT.md)
- [`ML_AND_KALMAN_SYSTEM_DOCUMENTATION.md`](../ML_AND_KALMAN_SYSTEM_DOCUMENTATION.md)
- [`MASTER_PROJECT_COMPREHENSIVE_REPORT.md`](../MASTER_PROJECT_COMPREHENSIVE_REPORT.md)
- [`reports/TECHNICAL_REPORT_GNSS_SIGNAL_FUSION_LIGHTGBM.md`](../reports/TECHNICAL_REPORT_GNSS_SIGNAL_FUSION_LIGHTGBM.md)
- [`fusion_files_and_derived_values.md`](../fusion_files_and_derived_values.md)

---

## 5. Verification Commands

To reproduce all audited numbers and verify pipeline integrity:

```powershell
# 1. Run full pytest suite (27 passing tests)
pytest -v

# 2. Run LODO cross-validation from scratch (reproducing Stage 1, Stage 2, Stage 3, and RTS metrics)
python verification/verify_step3_lodo_cv.py --model lightgbm

# 3. Run RTS smoother dedicated benchmark (reproducing 1.235m Horiz RMS / 2.052m 3D RMS)
python src/evaluate_rts_smoother.py

# 4. Run default production pipeline on test drive
python production/run_pipeline.py "10 KM/Round 1"

# 5. Run research experimental pipeline with Stage 2 enabled
python production/run_pipeline.py "10 KM/Round 1" --enable-experimental-ml

# 6. Run v2.0 pure-physics research benchmarks (Per-Stream Huber + q_v=0.10 + Fixed-Lag/Full RTS)
python src/experiment_v2_five_ideas.py
python src/experiment_v2_final_combo.py
```
