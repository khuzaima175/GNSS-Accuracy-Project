"""
run_statistical_validity_audit.py

End-to-End Execution of the 5-Tier Statistical Validity and Metrological Audit.
Replaces narrative benchmark claims with inferential hypothesis testing,
block bootstrap confidence intervals, NIS chi-square tests, and variance diagnostics.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from pyproj import Geod

from statistical_validation import (
    block_bootstrap_diff, rmse_metric, mae_metric, median_metric,
    wilcoxon_paired_test, cv_stability_analysis, check_prediction_collapse,
    validate_filter_nis, check_uncertainty_coverage, metrological_noise_floor_check
)
from train_fusion_model import load_round, FEATURE_COLUMNS
from train_invariant_lightgbm import INVARIANT_FEATURE_COLUMNS, lgb_params
from kalman_rts_smoother import rts_smooth_track, ACCEL_NOISE_STD_DEFAULT
from gnss_utils import latlon_to_local_enu, local_enu_to_latlon

GEOD = Geod(ellps="WGS84")


def load_all_benchmarks():
    """Loads all 842 benchmark epochs across Rounds 1, 2, and 3."""
    round_files = [
        ("data/processed/Round1 1026-1035/round1_fusion_dataset.csv", "data/processed/Round1 1026-1035/round1_baseline_error.csv", "Round 1"),
        ("data/processed/Round2 1049-1057/round2_fusion_dataset.csv", "data/processed/Round2 1049-1057/round2_baseline_error.csv", "Round 2"),
        ("data/processed/Round3 1105-1111/round3_fusion_dataset.csv", "data/processed/Round3 1105-1111/round3_baseline_error.csv", "Round 3")
    ]
    
    rounds = {}
    for f_fusion, f_base, name in round_files:
        df = load_round(f_fusion, f_base)
        df["round_name"] = name
        rounds[name] = df
        
    full_df = pd.concat([rounds[k] for k in rounds], ignore_index=True)
    return rounds, full_df


def audit_filter_and_sequential_methods(rounds, full_df):
    """
    Tier 1 & 4 Audit: Sequential Estimators & Filters vs Stage 1 Baseline
    Loads error series for Baseline, Forward Kalman, RTS, IMM, NHC/ZUPT, Sage-Husa, and FGO.
    """
    print("\n" + "="*80)
    print(" 🔬 TIER 1 AUDIT: SEQUENTIAL ESTIMATORS & FILTERS SIGNIFICANCE TESTING")
    print("="*80)
    
    # Load round error files for all algorithms
    round_dirs = [
        "data/processed/Round1 1026-1035",
        "data/processed/Round2 1049-1057",
        "data/processed/Round3 1105-1111"
    ]
    
    methods = {
        "Forward Kalman": ("kalman_error.csv", "kalman_horizontal_error_m"),
        "RTS Smoother": ("rts_error.csv", "rts_horizontal_error_m"),
        "IMM Filter": ("imm_error.csv", "imm_smooth_horizontal_error_m"),
        "NHC + ZUPT": ("nhc_error.csv", "nhc_smooth_horizontal_error_m"),
        "Sage-Husa AKF": ("akf_error.csv", "akf_smooth_horizontal_error_m"),
        "Factor Graph (FGO)": ("fgo_error.csv", "fgo_horizontal_error_m")
    }
    
    # Extract baseline horizontal errors
    base_horiz_err = full_df["weighted_horizontal_error_m"].to_numpy()
    
    results = []
    
    for name, (suffix, col_name) in methods.items():
        err_list = []
        for r_name, r_dir in [("Round 1", "data/processed/Round1 1026-1035"), ("Round 2", "data/processed/Round2 1049-1057"), ("Round 3", "data/processed/Round3 1105-1111")]:
            prefix = "round1" if "Round1" in r_dir else ("round2" if "Round2" in r_dir else "round3")
            path = f"{r_dir}/{prefix}_{suffix}"
            sub_df = pd.read_csv(path, parse_dates=["timestamp_utc"])
            # Merge on timestamp_utc with round benchmark to ensure exact 842 aligned rows
            merged_sub = rounds[r_name][["timestamp_utc"]].merge(sub_df[["timestamp_utc", col_name]], on="timestamp_utc", how="inner")
            err_list.append(merged_sub[col_name].to_numpy())
        
        method_horiz_err = np.concatenate(err_list)
        
        # Test vs Baseline
        boot_rmse = block_bootstrap_diff(base_horiz_err, method_horiz_err, metric_fn=rmse_metric, block_size=15)
        boot_mae = block_bootstrap_diff(base_horiz_err, method_horiz_err, metric_fn=mae_metric, block_size=15)
        boot_med = block_bootstrap_diff(base_horiz_err, method_horiz_err, metric_fn=median_metric, block_size=15)
        wilc = wilcoxon_paired_test(base_horiz_err, method_horiz_err)
        
        delta_rmse_pct = (boot_rmse["observed_diff"] / boot_rmse["observed_metric_a"]) * 100.0
        
        print(f"\n▶ {name} vs Stage 1 Baseline (n={len(base_horiz_err)} epochs):")
        print(f"  Baseline Horiz RMSE: {boot_rmse['observed_metric_a']:.4f} m | {name} Horiz RMSE: {boot_rmse['observed_metric_b']:.4f} m")
        print(f"  ΔRMSE: {boot_rmse['observed_diff']:+.4f} m ({delta_rmse_pct:+.2f}%)")
        print(f"  95% Block Bootstrap CI: [{boot_rmse['ci_lower']:+.4f} m, {boot_rmse['ci_upper']:+.4f} m]")
        print(f"  Wilcoxon Test: stat={wilc['statistic']:.1f}, p-value={wilc['p_value']:.4e} ({'p < 0.01' if wilc['is_significant'] else 'NOT significant'})")
        print(f"  Scientific Verdict: {boot_rmse['verdict']}")
        
        results.append({
            "comparison": f"{name} vs Baseline",
            "metric": "Horizontal RMSE (m)",
            "baseline_val": boot_rmse["observed_metric_a"],
            "candidate_val": boot_rmse["observed_metric_b"],
            "delta": boot_rmse["observed_diff"],
            "delta_pct": delta_rmse_pct,
            "ci_95_lower": boot_rmse["ci_lower"],
            "ci_95_upper": boot_rmse["ci_upper"],
            "wilcoxon_p": wilc["p_value"],
            "is_significant": boot_rmse["is_significant"],
            "verdict": boot_rmse["verdict"]
        })
        
    # Head-to-head: RTS Smoother vs Forward Kalman
    rts_list, kf_list = [], []
    for r_name, r_dir in [("Round 1", "data/processed/Round1 1026-1035"), ("Round 2", "data/processed/Round2 1049-1057"), ("Round 3", "data/processed/Round3 1105-1111")]:
        prefix = "round1" if "Round1" in r_dir else ("round2" if "Round2" in r_dir else "round3")
        rts_sub = pd.read_csv(f"{r_dir}/{prefix}_rts_error.csv", parse_dates=["timestamp_utc"])
        kf_sub = pd.read_csv(f"{r_dir}/{prefix}_kalman_error.csv", parse_dates=["timestamp_utc"])
        
        m_rts = rounds[r_name][["timestamp_utc"]].merge(rts_sub[["timestamp_utc", "rts_horizontal_error_m"]], on="timestamp_utc")
        m_kf = rounds[r_name][["timestamp_utc"]].merge(kf_sub[["timestamp_utc", "kalman_horizontal_error_m"]], on="timestamp_utc")
        
        rts_list.append(m_rts["rts_horizontal_error_m"].to_numpy())
        kf_list.append(m_kf["kalman_horizontal_error_m"].to_numpy())
        
    rts_err = np.concatenate(rts_list)
    kf_err = np.concatenate(kf_list)
    
    boot_rts_kf = block_bootstrap_diff(kf_err, rts_err, metric_fn=rmse_metric, block_size=15)
    wilc_rts_kf = wilcoxon_paired_test(kf_err, rts_err)
    
    print(f"\n▶ Head-to-Head: RTS Smoother vs Forward Kalman:")
    print(f"  Forward Kalman RMSE: {boot_rts_kf['observed_metric_a']:.4f} m | RTS Smoother RMSE: {boot_rts_kf['observed_metric_b']:.4f} m")
    print(f"  ΔRMSE: {boot_rts_kf['observed_diff']:+.4f} m (95% CI: [{boot_rts_kf['ci_lower']:+.4f} m, {boot_rts_kf['ci_upper']:+.4f} m])")
    print(f"  Wilcoxon p-value: {wilc_rts_kf['p_value']:.4e}")
    print(f"  Scientific Verdict: {boot_rts_kf['verdict']}")
    
    results.append({
        "comparison": "RTS Smoother vs Forward Kalman",
        "metric": "Horizontal RMSE (m)",
        "baseline_val": boot_rts_kf["observed_metric_a"],
        "candidate_val": boot_rts_kf["observed_metric_b"],
        "delta": boot_rts_kf["observed_diff"],
        "delta_pct": (boot_rts_kf["observed_diff"] / boot_rts_kf["observed_metric_a"]) * 100.0,
        "ci_95_lower": boot_rts_kf["ci_lower"],
        "ci_95_upper": boot_rts_kf["ci_upper"],
        "wilcoxon_p": wilc_rts_kf["p_value"],
        "is_significant": boot_rts_kf["is_significant"],
        "verdict": boot_rts_kf["verdict"]
    })
    
    return pd.DataFrame(results), rts_err, kf_err


def audit_kalman_filter_nis(rounds):
    """
    Tier 4 Audit: Normalized Innovation Squared (NIS) Consistency for RTS/Kalman Filter.
    Reconstructs innovations and innovation covariance matrices across all epochs.
    """
    print("\n" + "="*80)
    print(" 📡 TIER 4 AUDIT: KALMAN / RTS INNOVATION CONSISTENCY (NIS CHI-SQUARE TEST)")
    print("="*80)
    
    all_nis = []
    all_innovations = []
    all_covs = []
    per_round_slices = {}

    from kalman_raim_gated import raim_gated_kalman_track
    
    round_base_files = {
        "Round 1": (
            "data/processed/Round1 1026-1035/round1_baseline_error.csv",
            "data/processed/Round1 1026-1035/round1_fusion_dataset.csv",
        ),
        "Round 2": (
            "data/processed/Round2 1049-1057/round2_baseline_error.csv",
            "data/processed/Round2 1049-1057/round2_fusion_dataset.csv",
        ),
        "Round 3": (
            "data/processed/Round3 1105-1111/round3_baseline_error.csv",
            "data/processed/Round3 1105-1111/round3_fusion_dataset.csv",
        ),
    }

    std_cols = ["b2b_std_x", "b2b_std_y", "b2b_std_z", "l5_std_x", "l5_std_y", "l5_std_z"]

    for r_name, (b_path, f_path) in round_base_files.items():
        base_df = pd.read_csv(b_path, parse_dates=["timestamp_utc"])
        fus_df = pd.read_csv(f_path, parse_dates=["timestamp_utc"])
        # Align with the 842 dropped-clean epochs from rounds[r_name]
        df = rounds[r_name][["timestamp_utc"]].merge(base_df, on="timestamp_utc", how="inner")
        missing_std = [c for c in std_cols if c not in df.columns and c in fus_df.columns]
        if missing_std:
            df = df.merge(fus_df[["timestamp_utc"] + missing_std], on="timestamp_utc", how="left")
        df = df.sort_values("timestamp_utc").reset_index(drop=True)

        lat0, lon0, h0 = df["weighted_lat"].iloc[0], df["weighted_lon"].iloc[0], df["weighted_height"].iloc[0]
        e_arr, n_arr, u_arr = [], [], []
        for _, row in df.iterrows():
            e, n, u = latlon_to_local_enu(row["weighted_lat"], row["weighted_lon"], row["weighted_height"], lat0, lon0, h0)
            e_arr.append(e)
            n_arr.append(n)
            u_arr.append(u)

        # Calculate measurement variance R matching production kalman_rts_smoother.py
        if all(c in df.columns for c in std_cols):
            var_b2b = (df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2) / 3.0
            var_l5  = (df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)  / 3.0
            var_combined = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6))
            r_var = var_combined.to_numpy()
        else:
            r_var = np.full(len(df), 0.25)

        dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)
        dt_arr = np.where((~np.isfinite(dt_arr)) | (dt_arr <= 0), 1.0, dt_arr)
        
        # Run forward filter with step-by-step innovation tracking
        n_epochs = len(df)
        x_dim = 6
        x = np.array([e_arr[0], n_arr[0], u_arr[0], 0.0, 0.0, 0.0])
        P = np.eye(6) * 10.0
        H = np.zeros((3, 6))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        
        for k in range(n_epochs):
            dt = dt_arr[k]
            F = np.eye(6)
            F[0, 3] = F[1, 4] = F[2, 5] = dt
            
            q_std = ACCEL_NOISE_STD_DEFAULT
            Q_block = np.array([
                [0.25 * dt**4, 0.5 * dt**3],
                [0.5 * dt**3, dt**2]
            ]) * (q_std**2)
            
            Q = np.zeros((6, 6))
            for i_ax in range(3):
                Q[i_ax::3, i_ax::3] = Q_block
                
            if k > 0:
                x_pred = F @ x
                P_pred = F @ P @ F.T + Q
            else:
                x_pred = x
                P_pred = P
                
            z = np.array([e_arr[k], n_arr[k], u_arr[k]])
            R = np.eye(3) * r_var[k]
            
            v = z - H @ x_pred  # Innovation residual
            S = H @ P_pred @ H.T + R  # Innovation covariance
            
            K = P_pred @ H.T @ np.linalg.inv(S)
            x = x_pred + K @ v
            P = (np.eye(6) - K @ H) @ P_pred
            
            all_innovations.append(v)
            all_covs.append(S)

        r_start = len(all_innovations) - n_epochs
        r_nis_res = validate_filter_nis(all_innovations[r_start:], all_covs[r_start:], dof=3, alpha=0.05)
        raim_res = raim_gated_kalman_track(np.array(e_arr), np.array(n_arr), np.array(u_arr), r_var, dt_arr, accel_noise_std=ACCEL_NOISE_STD_DEFAULT)
        gs = raim_res["gate_status"]
        nom_mean = float(np.mean(raim_res["nis"][gs == 0])) if np.any(gs == 0) else float("nan")
        r_vals = np.array(r_nis_res["nis_series"])
        per_round_slices[r_name] = {
            "n": n_epochs,
            "mean": float(np.mean(r_vals)),
            "median": float(np.median(r_vals)),
            "p95": float(np.percentile(r_vals, 95)),
            "pct_le_935": float(np.mean(r_vals <= 9.3484) * 100.0),
            "raim_nom_mean": nom_mean,
            "raim_hard": int(np.sum(gs == 2)),
        }
            
    nis_res = validate_filter_nis(all_innovations, all_covs, dof=3, alpha=0.05)
    
    print(f"Total Filter Innovations Processed: n={len(all_innovations)} epochs (DOF=3)")
    print(f"  Empirical Mean NIS: {nis_res['mean_nis']:.4f}")
    print(f"  Theoretical 95% Chi-Square Envelope: [{nis_res['chi2_ci_95'][0]:.4f}, {nis_res['chi2_ci_95'][1]:.4f}]")
    print(f"  Filter Consistency: {'PASS (Well-Calibrated)' if nis_res['is_consistent'] else 'FAIL'}")
    print(f"  Metrological Diagnosis: {nis_res['diagnosis']}")
    print("  Per-Round NIS Breakdown:")
    for rn, st in per_round_slices.items():
        print(f"    • {rn} (n={st['n']}): Mean={st['mean']:.3f}, Median={st['median']:.3f}, p95={st['p95']:.2f}, <=9.35: {st['pct_le_935']:.1f}% | RAIM Nominal Mean={st['raim_nom_mean']:.2f} (hard={st['raim_hard']})")
    
    return nis_res


def audit_machine_learning_models(rounds, full_df):
    """
    Tier 2 Audit: Machine Learning Overfitting, Fold Variance, & Variance Collapse
    """
    print("\n" + "="*80)
    print(" 🤖 TIER 2 AUDIT: MACHINE LEARNING CROSS-VALIDATION & VARIANCE COLLAPSE")
    print("="*80)
    
    # 1. Evaluate Invariant LightGBM Cross-Validation Fold Disparity
    fold_base_v_rms = {}
    fold_lgbm_v_rms = {}
    fold_preds = {}
    fold_targets = {}
    
    for test_idx, r_name in enumerate(sorted(rounds.keys()), 1):
        train_df = pd.concat([rounds[k] for k in rounds if k != r_name], ignore_index=True)
        test_df = rounds[r_name].copy()
        
        m = LGBMRegressor(**lgb_params)
        m.fit(train_df[INVARIANT_FEATURE_COLUMNS], train_df["target_up_m"])
        p_u = m.predict(test_df[INVARIANT_FEATURE_COLUMNS])
        
        corr_h = test_df["weighted_height"].to_numpy() + p_u
        v_err = np.abs(corr_h - test_df["truth_height"].to_numpy())
        base_v = test_df["weighted_vertical_error_m"].to_numpy()
        
        fold_base_v_rms[r_name] = np.sqrt(np.mean(base_v**2))
        fold_lgbm_v_rms[r_name] = np.sqrt(np.mean(v_err**2))
        fold_preds[r_name] = p_u
        fold_targets[r_name] = test_df["target_up_m"].to_numpy()
        
    cv_base = cv_stability_analysis(fold_base_v_rms)
    cv_lgbm = cv_stability_analysis(fold_lgbm_v_rms)
    
    print("\n▶ Cross-Validation Stability Analysis (LODO-CV across Rounds):")
    print(f"  Stage 1 Baseline Fold RMS: Round 1={fold_base_v_rms['Round 1']:.3f}m, Round 2={fold_base_v_rms['Round 2']:.3f}m, Round 3={fold_base_v_rms['Round 3']:.3f}m")
    print(f"  Baseline CV Fold Disparity: {cv_base['max_min_ratio']:.2f}x fold spread (CV ratio = {cv_base['cv_ratio']:.3f})")
    print(f"  LightGBM Invariant Fold RMS: Round 1={fold_lgbm_v_rms['Round 1']:.3f}m, Round 2={fold_lgbm_v_rms['Round 2']:.3f}m, Round 3={fold_lgbm_v_rms['Round 3']:.3f}m")
    print(f"  LightGBM Fold Disparity: {cv_lgbm['max_min_ratio']:.2f}x fold spread (CV ratio = {cv_lgbm['cv_ratio']:.3f})")
    print(f"  Diagnosis: {cv_lgbm['diagnosis']}")
    
    # 2. Prediction Degeneracy & Variance Collapse Audit
    all_y_true = np.concatenate([fold_targets[k] for k in fold_targets])
    all_y_pred = np.concatenate([fold_preds[k] for k in fold_preds])
    
    collapse_res = check_prediction_collapse(all_y_true, all_y_pred)
    print("\n▶ Prediction Variance & Degeneracy Check (Training Benchmark Sets):")
    print(f"  Target Residual Variance Var(y): {collapse_res['var_true']:.4f} m²")
    print(f"  Model Prediction Variance Var(ŷ): {collapse_res['var_pred']:.4f} m²")
    print(f"  Variance Ratio Var(ŷ)/Var(y): {collapse_res['variance_ratio']:.4f} (Threshold >= 0.15)")
    print(f"  IQR Ratio IQR(ŷ)/IQR(y): {collapse_res['iqr_ratio']:.4f}")
    print(f"  Status: {collapse_res['status']}")
    
    # 3. Blind 10 KM Field Drives Variance Collapse Check
    k1 = pd.read_csv("10 KM/Round 1/10km_aligned_fusion_dataset.csv")
    k2 = pd.read_csv("10 KM/Round 2/10km_aligned_fusion_dataset.csv")
    
    # Train invariant model on all 842 benchmark rows
    full_train = pd.concat([rounds[k] for k in rounds], ignore_index=True)
    m_prod = LGBMRegressor(**lgb_params)
    m_prod.fit(full_train[INVARIANT_FEATURE_COLUMNS], full_train["target_up_m"])
    
    k1_pred = m_prod.predict(k1[INVARIANT_FEATURE_COLUMNS].fillna(0.0))
    k2_pred = m_prod.predict(k2[INVARIANT_FEATURE_COLUMNS].fillna(0.0))
    
    print("\n▶ 10 KM Blind Field Drives Dynamic Range Audit:")
    print(f"  10 KM Drive 1 (n={len(k1_pred)}): min={k1_pred.min():.3f}m, max={k1_pred.max():.3f}m, std={k1_pred.std():.3f}m (Dynamic Range: {k1_pred.max() - k1_pred.min():.3f}m)")
    print(f"  10 KM Drive 2 (n={len(k2_pred)}): min={k2_pred.min():.3f}m, max={k2_pred.max():.3f}m, std={k2_pred.std():.3f}m (Dynamic Range: {k2_pred.max() - k2_pred.min():.3f}m)")
    
    # Test significance of Pooled Invariant LightGBM Vertical error vs Baseline
    pooled_base_v = full_df["weighted_vertical_error_m"].to_numpy()
    pooled_corr_h = full_df["weighted_height"].to_numpy() + all_y_pred
    pooled_lgbm_v = np.abs(pooled_corr_h - full_df["truth_height"].to_numpy())
    
    boot_lgbm_v = block_bootstrap_diff(pooled_base_v, pooled_lgbm_v, metric_fn=rmse_metric, block_size=15)
    wilc_lgbm_v = wilcoxon_paired_test(pooled_base_v, pooled_lgbm_v)
    
    print("\n▶ Pooled Invariant LightGBM Vertical Error vs Stage 1 Baseline:")
    print(f"  Baseline Vertical RMSE: {boot_lgbm_v['observed_metric_a']:.4f} m | LightGBM Vertical RMSE: {boot_lgbm_v['observed_metric_b']:.4f} m")
    print(f"  ΔRMSE: {boot_lgbm_v['observed_diff']:+.4f} m (95% CI: [{boot_lgbm_v['ci_lower']:+.4f} m, {boot_lgbm_v['ci_upper']:+.4f} m])")
    print(f"  Wilcoxon p-value: {wilc_lgbm_v['p_value']:.4e}")
    print(f"  Scientific Verdict: {boot_lgbm_v['verdict']}")
    
    ml_res_df = pd.DataFrame([{
        "comparison": "Invariant LightGBM (Vertical) vs Baseline",
        "metric": "Vertical RMSE (m)",
        "baseline_val": boot_lgbm_v["observed_metric_a"],
        "candidate_val": boot_lgbm_v["observed_metric_b"],
        "delta": boot_lgbm_v["observed_diff"],
        "delta_pct": (boot_lgbm_v["observed_diff"] / boot_lgbm_v["observed_metric_a"]) * 100.0,
        "ci_95_lower": boot_lgbm_v["ci_lower"],
        "ci_95_upper": boot_lgbm_v["ci_upper"],
        "wilcoxon_p": wilc_lgbm_v["p_value"],
        "is_significant": boot_lgbm_v["is_significant"],
        "verdict": boot_lgbm_v["verdict"]
    }])
    
    return ml_res_df, all_y_true, all_y_pred, k1_pred, k2_pred


def audit_metrological_ground_truth(full_df):
    """
    Tier 3 Audit: Metrological Ground Truth & Baseline Noise Floor Check
    Evaluates L5 receiver empirical noise floor and tests whether claimed gains exceed it.
    """
    print("\n" + "="*80)
    print(" 📐 TIER 3 AUDIT: METROLOGICAL REFERENCE UNCERTAINTY & NOISE FLOOR")
    print("="*80)
    
    # Calculate empirical L5 horizontal error against Survey-Grade NRTK Ground Truth
    l5_horiz_err = []
    for _, row in full_df.iterrows():
        _, _, d = GEOD.inv(row["l5_lon"], row["l5_lat"], row["truth_lon"], row["truth_lat"])
        l5_horiz_err.append(d)
    l5_horiz_err = np.array(l5_horiz_err)
    
    l5_rms = np.sqrt(np.mean(l5_horiz_err**2))
    l5_std = np.std(l5_horiz_err)
    l5_median = np.median(l5_horiz_err)
    
    print(f"L5 Consumer Stream Metrological Error (vs Survey NRTK Ground Truth, n={len(l5_horiz_err)}):")
    print(f"  L5 Horizontal RMS Error: {l5_rms:.4f} m")
    print(f"  L5 Standard Deviation (σ_noise): {l5_std:.4f} m")
    print(f"  L5 2-Sigma Metrological Noise Floor (2σ): {2.0 * l5_std:.4f} m")
    
    # Audit historical claims against L5 noise floor
    claims = [
        ("RTS Smoother (+0.027m claimed gain)", 0.027),
        ("Forward Kalman (+0.002m claimed gain)", 0.002),
        ("IMM Filter (+0.023m claimed gain)", 0.023),
        ("Physics ECEF Baseline (+10.0m gain vs SPP)", 10.0)
    ]
    
    noise_audit_rows = []
    print("\n▶ Gating Algorithm Claims Against Reference Noise Floor:")
    for claim_name, gain in claims:
        gate_res = metrological_noise_floor_check(gain, l5_std)
        print(f"  • {claim_name}:")
        print(f"    SNR: {gate_res['signal_to_noise_db']:+.1f} dB | Floor: {gate_res['noise_floor_2sigma_m']:.3f} m | Verdict: {gate_res['verdict']}")
        noise_audit_rows.append({
            "claim": claim_name,
            "claimed_gain_m": gain,
            "reference_noise_std_m": l5_std,
            "noise_floor_2sigma_m": gate_res["noise_floor_2sigma_m"],
            "snr_db": gate_res["signal_to_noise_db"],
            "is_provable": gate_res["is_provable"],
            "verdict": gate_res["verdict"]
        })
        
    return pd.DataFrame(noise_audit_rows), l5_horiz_err


def audit_uncertainty_quantification(rounds):
    """
    Tier 5 Audit: Uncertainty Quantification & Prediction Interval Coverage Calibration
    """
    print("\n" + "="*80)
    print(" 🎯 TIER 5 AUDIT: UNCERTAINTY QUANTIFICATION & CONFORMAL COVERAGE")
    print("="*80)
    
    from try_quantile_regression import fit_quantile_model
    from conformal_uncertainty import compute_cqr_scores, adaptive_conformal_inference
    
    all_coverage, all_widths, all_y_true = [], [], []
    q10_preds, q90_preds = [], []
    
    for test_idx, r_name in enumerate(sorted(rounds.keys()), 1):
        train_df = pd.concat([rounds[k] for k in rounds if k != r_name], ignore_index=True)
        test_df = rounds[r_name].copy()
        
        X_tr = train_df[FEATURE_COLUMNS].to_numpy()
        X_te = test_df[FEATURE_COLUMNS].to_numpy()
        
        y_tr = train_df["weighted_horizontal_error_m"].to_numpy()
        y_te = test_df["weighted_horizontal_error_m"].to_numpy()
        
        m_10 = fit_quantile_model(X_tr, y_tr, 0.10)
        m_90 = fit_quantile_model(X_tr, y_tr, 0.90)
        
        p_10 = m_10.predict(X_te)
        p_90 = m_90.predict(X_te)
        p_90 = np.maximum(p_90, p_10)  # Monotonicity
        
        cov_res = check_uncertainty_coverage(y_te, p_10, p_90, nominal_level=0.80)
        print(f"Fold {r_name} (n={len(y_te)}):")
        print(f"  Target Coverage: 80.0% | Empirical Coverage: {cov_res['empirical_coverage']*100.0:.1f}% | Avg Width: {cov_res['mean_interval_width']:.3f} m")
        print(f"  Calibration Verdict: {cov_res['verdict']}")
        
        all_coverage.append((y_te >= p_10) & (y_te <= p_90))
        all_widths.append(p_90 - p_10)
        all_y_true.append(y_te)
        q10_preds.append(p_10)
        q90_preds.append(p_90)
        
    pooled_cov = np.concatenate(all_coverage)
    pooled_w = np.concatenate(all_widths)
    pooled_y = np.concatenate(all_y_true)
    
    pooled_cov_res = check_uncertainty_coverage(pooled_y, np.concatenate(q10_preds), np.concatenate(q90_preds), nominal_level=0.80)
    print(f"\n▶ Pooled Raw Quantile Calibration (n={len(pooled_y)} epochs):")
    print(f"  Empirical Coverage: {pooled_cov_res['empirical_coverage']*100.0:.2f}% (Nominal 80.0%)")
    print(f"  Mean Interval Width (Sharpness): {pooled_cov_res['mean_interval_width']:.3f} m")
    print(f"  Overall Calibration Verdict: {pooled_cov_res['verdict']}")

    # Conformalized Quantile Regression (Cross-Round CQR) & Online ACI on Invariant Features
    alpha = 0.20
    r_keys = sorted(rounds.keys())
    inv_y, inv_raw_lo, inv_raw_hi, cqr_lo_list, cqr_hi_list, aci_lo_list, aci_hi_list = [], [], [], [], [], [], []
    for test_r in r_keys:
        other = [k for k in r_keys if k != test_r]
        cal_scores_list = []
        for cal_r in other:
            tr_r = [k for k in other if k != cal_r][0]
            X_tr_c = rounds[tr_r][INVARIANT_FEATURE_COLUMNS].fillna(0.0).to_numpy()
            y_tr_c = rounds[tr_r]["weighted_horizontal_error_m"].to_numpy()
            X_cal_c = rounds[cal_r][INVARIANT_FEATURE_COLUMNS].fillna(0.0).to_numpy()
            y_cal_c = rounds[cal_r]["weighted_horizontal_error_m"].to_numpy()
            m10_c = fit_quantile_model(X_tr_c, y_tr_c, alpha / 2.0)
            m90_c = fit_quantile_model(X_tr_c, y_tr_c, 1.0 - alpha / 2.0)
            lo_c = m10_c.predict(X_cal_c)
            hi_c = np.maximum(m90_c.predict(X_cal_c), lo_c)
            cal_scores_list.append(compute_cqr_scores(y_cal_c, lo_c, hi_c))
        scores = np.concatenate(cal_scores_list)

        tr_df = pd.concat([rounds[k] for k in other], ignore_index=True)
        te_df = rounds[test_r]
        X_tr_all = tr_df[INVARIANT_FEATURE_COLUMNS].fillna(0.0).to_numpy()
        y_tr_all = tr_df["weighted_horizontal_error_m"].to_numpy()
        X_te_all = te_df[INVARIANT_FEATURE_COLUMNS].fillna(0.0).to_numpy()
        y_te_all = te_df["weighted_horizontal_error_m"].to_numpy()

        m10_f = fit_quantile_model(X_tr_all, y_tr_all, alpha / 2.0)
        m90_f = fit_quantile_model(X_tr_all, y_tr_all, 1.0 - alpha / 2.0)
        t_lo = m10_f.predict(X_te_all)
        t_hi = np.maximum(m90_f.predict(X_te_all), t_lo)

        n_cal = len(scores)
        q_lvl = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal))
        q_hat = float(np.quantile(scores, q_lvl, method="higher"))
        cqr_lo = np.maximum(0.0, t_lo - q_hat)
        cqr_hi = t_hi + q_hat

        aci_lo, aci_hi, _ = adaptive_conformal_inference(
            y_te_all, t_lo, t_hi, scores, alpha=alpha, gamma=0.05, non_negative=True
        )

        inv_y.append(y_te_all)
        inv_raw_lo.append(t_lo); inv_raw_hi.append(t_hi)
        cqr_lo_list.append(cqr_lo); cqr_hi_list.append(cqr_hi)
        aci_lo_list.append(aci_lo); aci_hi_list.append(aci_hi)

    py = np.concatenate(inv_y)
    conformal_rows = [
        {
            "method": "Raw Quantile (Full Features)",
            "nominal_coverage": 0.80,
            "empirical_coverage": pooled_cov_res["empirical_coverage"],
            "mean_width_m": pooled_cov_res["mean_interval_width"],
            "verdict": pooled_cov_res["verdict"],
        }
    ]
    print("\n▶ Conformal Uncertainty Calibration Comparison (Nominal 80.0%, Invariant Features):")
    for label, lo_arr, hi_arr in [
        ("Raw Quantile (Invariant Features)", inv_raw_lo, inv_raw_hi),
        ("Blind Cross-Round CQR", cqr_lo_list, cqr_hi_list),
        ("Online Adaptive Conformal (ACI)", aci_lo_list, aci_hi_list),
    ]:
        res = check_uncertainty_coverage(py, np.concatenate(lo_arr), np.concatenate(hi_arr), nominal_level=0.80)
        print(f"  • {label:34s}: Cov = {res['empirical_coverage']*100:6.2f}% | Width = {res['mean_interval_width']:.3f} m | {res['verdict']}")
        conformal_rows.append({
            "method": label,
            "nominal_coverage": 0.80,
            "empirical_coverage": res["empirical_coverage"],
            "mean_width_m": res["mean_interval_width"],
            "verdict": res["verdict"],
        })

    conformal_df = pd.DataFrame(conformal_rows)
    return pooled_cov_res, conformal_df, pooled_y, np.concatenate(q10_preds), np.concatenate(q90_preds)


def main():
    print("="*80)
    print(" 🚀 STARTING 5-TIER COMPREHENSIVE STATISTICAL VALIDITY AUDIT")
    print("="*80)
    
    rounds, full_df = load_all_benchmarks()
    
    # 1. Filters & Sequential Estimators
    filter_df, rts_err, kf_err = audit_filter_and_sequential_methods(rounds, full_df)
    
    # 2. Kalman / RTS Innovation Consistency (NIS)
    nis_res = audit_kalman_filter_nis(rounds)
    
    # 3. Machine Learning Overfitting & Variance Collapse
    ml_df, y_true, y_pred, k1_pred, k2_pred = audit_machine_learning_models(rounds, full_df)
    
    # 4. Metrological Ground Truth & Baseline Noise Floor
    noise_df, l5_err = audit_metrological_ground_truth(full_df)
    
    # 5. Uncertainty Quantification & Coverage
    uq_res, conformal_df, uq_y, uq_q10, uq_q90 = audit_uncertainty_quantification(rounds)
    
    # Merge and Save Master Audit CSVs
    combined_significance_df = pd.concat([filter_df, ml_df], ignore_index=True)
    combined_significance_df.to_csv("results/statistical_validity_audit_summary.csv", index=False)
    print("\n✓ Exported: results/statistical_validity_audit_summary.csv")
    
    noise_df.to_csv("results/metrological_noise_floor_audit.csv", index=False)
    print("✓ Exported: results/metrological_noise_floor_audit.csv")

    conformal_df.to_csv("results/conformal_uncertainty_audit.csv", index=False)
    print("✓ Exported: results/conformal_uncertainty_audit.csv")
    
    # Save NIS time series for plotting
    pd.DataFrame({"epoch": np.arange(len(nis_res["nis_series"])), "nis": nis_res["nis_series"]}).to_csv("results/filter_nis_time_series.csv", index=False)
    print("✓ Exported: results/filter_nis_time_series.csv")
    
    print("\n" + "="*80)
    print(" 🏁 5-TIER STATISTICAL VALIDITY AUDIT COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
