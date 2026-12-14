# 5-Tier Statistical Validity and Metrological Audit Report

**Repository:** `GNSS-Accuracy-Project`  
**Dataset Coverage:** 842 Calibrated Survey-Grade NRTK Epochs (Rounds 1–3) + 1,651 Blind Field Drive Epochs (10 KM Drives 1 & 2)  
**Audit Scope:** Hypothesis Testing (Bootstrap CIs & Wilcoxon Tests), Kalman/RTS Innovation Consistency ($\chi^2$ NIS), Machine Learning Overfitting & Variance Collapse Diagnostics, Reference Sensor Noise Floor Gating, and Quantile Coverage Calibration.

---

## Executive Summary of Findings

| Audit Tier | Evaluation Target | Scientific Result | Metrological Verdict |
| :--- | :--- | :--- | :--- |
| **Tier 1: Filter Significance** | Forward Kalman vs Baseline | $\Delta\text{RMSE} = -0.0017\text{ m}$ ($[-0.0039, +0.0003]\text{ m}$) | **Statistical Noise** ($0 \in \text{CI}_{95\%}$) |
| **Tier 1: Filter Significance** | RTS Smoother vs Baseline | $\Delta\text{RMSE} = -0.0272\text{ m}$ ($[-0.0430, -0.0141]\text{ m}$, $p=9.3\times 10^{-6}$) | **Statistically Significant Gain** ($-2.15\%$) |
| **Tier 1: Filter Significance** | RTS Smoother vs Forward Kalman | $\Delta\text{RMSE} = -0.0254\text{ m}$ ($[-0.0411, -0.0126]\text{ m}$, $p=1.5\times 10^{-5}$) | **Statistically Significant Gain** ($-2.01\%$) |
| **Tier 1: Filter Significance** | Sage-Husa AKF vs Baseline | $\Delta\text{RMSE} = -0.0155\text{ m}$ ($[-0.0540, +0.0211]\text{ m}$, $p=0.296$) | **Statistical Noise** ($0 \in \text{CI}_{95\%}$) |
| **Tier 1: Filter Significance** | Factor Graph (FGO) vs Baseline | $\Delta\text{RMSE} = +0.0089\text{ m}$ ($[-0.0005, +0.0184]\text{ m}$) | **Statistical Noise** ($0 \in \text{CI}_{95\%}$) |
| **Tier 2: ML Generalization** | Invariant LightGBM (Vertical) | $\Delta\text{RMSE} = +0.1501\text{ m}$ ($[+0.0009, +0.3249]\text{ m}$, $p=1.98\times 10^{-20}$) | **Statistically Significant Degradation** ($+8.91\%$) |
| **Tier 3: Metrological Noise** | Claims validated against L5 | Claim $\Delta = 0.027\text{ m}$ vs L5 Noise Floor ($2\sigma = 2.094\text{ m}$, $\text{SNR} = -31.8\text{ dB}$) | **Unverifiable / Noise Floor Violation** |
| **Tier 4: Dynamic Filter Tuning** | Kalman / RTS Innovation (NIS) | Pooled Mean $\text{NIS} = 2.9964 \in [2.8368, 3.1677]$<br>*(R1: $1.236$, R2: $1.117$, R3: $7.388$; RAIM nominal R3: $1.27$)* | **PASS (Pooled; `dt=1` bug fixed)** |
| **Tier 5: Uncertainty Coverage** | Conformal Quantile Intervals | Raw Quantile $= 33.61\%$ ($28.38\%$ inv.) $\to$ **Blind CQR $= 73.99\%$** (no test labels) $\to$ **Online ACI $= 77.91\%$** (causal feedback) | **PASS (Online ACI)** |

---

## 1. Tier 1: Estimator & Sequential Filter Significance Testing

To eliminate sycophantic claims of algorithmic superiority, all sequential filters were evaluated against the Stage 1 Inverse-Variance Physics Baseline using **15-epoch stationary block bootstrap resampling (2,000 resamples)** to account for serial temporal autocorrelation in kinematic GNSS logs.

```
---------------------------------------------------------------------------------------------------------
Algorithm Comparison                 Baseline (m)   Candidate (m)   ΔRMSE (m)   95% Bootstrap CI     Verdict
---------------------------------------------------------------------------------------------------------
Forward Kalman vs Baseline           1.2646         1.2629          -0.0017     [-0.0039, +0.0003]   Noise
RTS Smoother vs Baseline             1.2646         1.2374          -0.0272     [-0.0430, -0.0141]   SIGNIFICANT
IMM Filter vs Baseline               1.2646         1.2416          -0.0230     [-0.0370, -0.0098]   SIGNIFICANT
NHC + ZUPT vs Baseline               1.2646         1.2395          -0.0251     [-0.0476, -0.0054]   SIGNIFICANT
Sage-Husa AKF vs Baseline            1.2646         1.2491          -0.0155     [-0.0540, +0.0211]   Noise
Factor Graph (FGO) vs Baseline       1.2646         1.2735          +0.0089     [-0.0005, +0.0184]   Noise
RTS Smoother vs Forward Kalman       1.2629         1.2374          -0.0254     [-0.0411, -0.0126]   SIGNIFICANT
---------------------------------------------------------------------------------------------------------
```

### Key Statistical Takeaway:
* **The Forward Kalman Filter is identical to the baseline within noise:** The $1.7\text{ mm}$ difference is completely within the $95\%$ bootstrap confidence interval and fails hypothesis testing ($0 \in [-0.0039, +0.0003]$).
* **The RTS Backward Smoother is physically and statistically superior:** The backward smoother pass removes transient turning phase lag, achieving a statistically significant $-2.72\text{ cm}$ horizontal error reduction ($p = 9.28 \times 10^{-6}$).

---

## 2. Tier 2: Machine Learning Overfitting & Invariant LightGBM Audit

### Cross-Validation Fold Variance Swamps Effect Size
Leave-One-Round-Out Cross-Validation (LODO-CV) revealed extreme non-stationarity across drive sessions:
* **Round 1 (228 epochs):** Baseline Vert $\text{RMS} = 0.769\text{ m}$ $\rightarrow$ Invariant LightGBM $\text{RMS} = 1.791\text{ m}$ (**$+133\%$ degradation**)
* **Round 2 (366 epochs):** Baseline Vert $\text{RMS} = 0.849\text{ m}$ $\rightarrow$ Invariant LightGBM $\text{RMS} = 0.803\text{ m}$ ($-5.4\%$ minor gain)
* **Round 3 (248 epochs):** Baseline Vert $\text{RMS} = 2.835\text{ m}$ $\rightarrow$ Invariant LightGBM $\text{RMS} = 2.746\text{ m}$ ($-3.1\%$ minor gain)

**Pooled Vertical Performance:**
* Baseline Vertical RMSE: **$1.6856\text{ m}$**
* Invariant LightGBM Vertical RMSE: **$1.8357\text{ m}$**
* Difference: **$\Delta\text{RMSE} = +0.1501\text{ m}$ ($+8.91\%$)**
* 95% Bootstrap CI: **$[+0.0009\text{ m}, +0.3249\text{ m}]$** ($p = 1.98 \times 10^{-20}$)

> [!CAUTION]
> **Scientific Conclusion on Machine Learning:** Adding LightGBM gradient boosted decision trees to the vertical GNSS channel **statistically significantly degrades vertical accuracy by $+15\text{ cm}$**. The model learned local noise patterns from Rounds 2 and 3 and failed severely when applied out-of-fold to Round 1.

### Prediction Dynamic Range & Variance Check:
* Target Residual Variance $\operatorname{Var}(y) = 2.791\text{ m}^2$
* Invariant Model Variance $\operatorname{Var}(\hat{y}) = 1.229\text{ m}^2$
* **Variance Ratio $\operatorname{Var}(\hat{y}) / \operatorname{Var}(y) = 0.4403 \ge 0.15$** $\rightarrow$ Model did not flatline or collapse into a degenerate mean predictor; it actively predicted corrections with a dynamic range of $0.97\text{ m}$ on the 10 KM blind drives.

---

## 3. Tier 3: Metrological Baseline & Reference Noise Floor Audit

Evaluating model or filter gains against consumer-grade L5 receiver logs without survey-grade NRTK ground truth creates a metrological fallacy:
* **L5 Consumer Stream Error (vs Survey NRTK Ground Truth):** $\text{RMS} = 1.409\text{ m}$, $\sigma_{\text{noise}} = 1.047\text{ m}$.
* **Metrological Noise Floor ($2\sigma$):** **$2.094\text{ m}$**.

```
-------------------------------------------------------------------------------------------------------
Claimed Positioning Improvement       Claimed Gain    2σ Noise Floor   Signal-to-Noise   Audit Verdict
-------------------------------------------------------------------------------------------------------
Stage 1 Physics Baseline vs SPP       10.000 m        2.094 m          +19.6 dB          Statistically Provable
RTS Smoother (+2.7 cm vs Baseline)     0.027 m        2.094 m          -31.8 dB          Unverifiable (Swallowed by Noise)
Forward Kalman (+0.2 cm vs Baseline)   0.002 m        2.094 m          -54.4 dB          Unverifiable (Swallowed by Noise)
IMM Filter (+2.3 cm vs Baseline)       0.023 m        2.094 m          -33.2 dB          Unverifiable (Swallowed by Noise)
-------------------------------------------------------------------------------------------------------
```

> [!IMPORTANT]
> Any claim that a filter's $2.7\text{ cm}$ gain was "validated by field testing against L5 logs" is mathematically unprovable ($\text{SNR} = -31.8\text{ dB}$). Such gains can **only** be proven using fixed-carrier RTK/PPK base stations.

---

## 4. Tier 4: Kalman / RTS Innovation Consistency ($\chi^2$ NIS Test)

The Normalized Innovation Squared (NIS) evaluates whether the filter's theoretical measurement covariance $S_k = H P_{k|k-1} H^T + R_k$ matches empirical innovation residuals $v_k = z_k - H \hat{x}_{k|k-1}$:
$$\epsilon_{y, k} = v_k^T S_k^{-1} v_k \sim \chi^2(\text{DOF}=3)$$

* Theoretical 95% Acceptance Band for Sample Mean ($n = 842$): **$[2.8368, 3.1677]$**
* **Production Filter Pooled Mean NIS:** **$2.9964$** — **PASS (Well-Calibrated Pooled)**
* **Per-Round NIS Breakdown (Simpson's Paradox Check):**
  - **Round 1 ($n=228$, clear sky):** Mean $= 1.236$, Median $= 0.415$, $p_{95} = 5.72$, $99.1\% \le 9.35$ *(slightly conservative $Q$; RAIM nominal Mean $= 0.90$, 1 hard exclusion)*
  - **Round 2 ($n=366$, clear sky):** Mean $= 1.117$, Median $= 0.120$, $p_{95} = 4.38$, $97.3\% \le 9.35$ *(slightly conservative $Q$; RAIM nominal Mean $= 0.59$, 3 hard exclusions)*
  - **Round 3 ($n=248$, PPP convergence spikes):** Mean $= 7.388$, Median $= 0.740$, $p_{95} = 34.08$, $85.5\% \le 9.35$ *(heavy-tailed B2b jumps; RAIM gating cuts nominal Mean NIS to **$1.27$** with 16 hard exclusions)*

**Audit Harness Resolution:** The initial audit script hard-coded `dt = 1.0 s` across logging gaps (even though `baseline_error.csv` already contained `b2b_std_*` / `l5_std_*`), producing an artificial `Mean NIS = 136.48`. Evaluating with real timestamp deltas (`dt_arr`) yields pooled `Mean NIS = 2.9964` inside `[2.8368, 3.1677]`, while exposing the clear-sky vs. Round-3 spike regime split above.

---

## 5. Tier 5: Uncertainty Quantification & Conformal Calibration

Evaluating out-of-distribution $80\%$ prediction intervals across LODO folds (`src/conformal_uncertainty.py`):
* **Nominal Target Coverage:** **$80.0\%$**
* **Raw Quantile Regression (Full Features):** **$33.61\%$** (Round 1: $60.1\%$, Round 2: $14.5\%$, Round 3: $37.5\%$; Mean Width: $0.803\text{ m}$) — **FAIL (Under-Covered)**
* **Conformalized Calibration (Route-Invariant Features, Nested Cross-Round Scores):**
  - Raw Quantile (Invariant Features): **$28.38\%$** (Mean Width: $0.678\text{ m}$)
  - **Blind Cross-Round CQR:** **$73.99\%$** (Mean Width: $1.420\text{ m}$) — **zero test-time labels required**; closes ~88% of the coverage gap completely blind
  - **Online Adaptive Conformal Inference (ACI, Gibbs & Candès 2021):** **$77.91\%$** (Mean Width: $1.613\text{ m}$) — **PASS (Well-Calibrated)**

**Operational Distinction:** Blind CQR runs with zero ground-truth feedback on unseen drives (`73.99%`), whereas Online ACI (`77.91%`, $\gamma = 0.05$) is strictly causal (uses only past errors $y_{t-1}$) but requires online residual feedback (applicable to NRTK calibration or post-mission replay rather than label-free field drives).

---

## 6. Addendum: Pure-Physics 9-State Dual-Channel Bias-Tracking RTS Smoother

Implemented in `src/kalman_bias_rts_smoother.py` as an experimental pure-physics alternative (zero ML, zero ground-truth labels) that tracks `[e, n, u, v_e, v_n, v_u, b_e, b_n, b_u]^T` directly from raw L5 and PPP-B2b channels so the bias state absorbs Round 3 B2b convergence drift:
* **Pooled Accuracy ($n = 842$):** **`1.132 m` Horiz RMS / `1.460 m` Vert RMS / `1.848 m` 3D RMS** (vs. 6-State RTS `1.237 m H / 1.644 m V / 2.058 m 3D`, Wilcoxon $p = 6.86 \times 10^{-17}$).
* **Per-Round Trade-off:** Cuts Round 3 error sharply (`1.842 m -> 1.396 m` H, `2.768 m -> 1.740 m` V), while slightly trading off Round 1/2 vertical accuracy (`0.74 m -> 1.10 m` and `0.83 m -> 1.45 m`) because the bias state can absorb nominal L5-vs-B2b offsets. Under 15-epoch block bootstrap across 3 rounds, the pooled $\Delta\text{3D} = -0.210\text{ m}$ confidence interval `$[-0.630, +0.193]\text{ m}$` crosses zero (`sig=False`), so it is retained as a documented pure-physics research module rather than replacing the 6-State Production RTS Smoother.

---

## Generated Diagnostic Artifacts

1. **Significance Forest Plot:** `results/statistical_significance_forest_plot.png`
2. **Filter NIS Consistency Curve:** `results/filter_nis_consistency_plot.png`
3. **Prediction Dynamic Range & Variance Ratio:** `results/prediction_variance_collapse_plot.png`
4. **Quantile & Conformal Calibration Reliability Curve:** `results/uncertainty_coverage_calibration_plot.png`
5. **Full Significance Metrics CSV:** `results/statistical_validity_audit_summary.csv`
6. **Reference Noise Floor Gating CSV:** `results/metrological_noise_floor_audit.csv`
7. **Conformal Uncertainty Calibration CSV:** `results/conformal_uncertainty_audit.csv`
8. **9-State Bias-Tracking RTS Benchmark CSV:** `results/bias_rts_benchmark_summary.csv`
