"""
run_advanced_ml_suite.py

Executes all 5 advanced ML experiments sequentially across Round 1, Round 2, and Round 3
processed GNSS datasets using Leave-One-Round-Out (LORO) cross-validation.

Safeguards Enforced:
1. Boundary Leakage Prevention (asserts row 0 lag/delta is NaN per round).
2. Per-Fold Consistency Checking (reports fold-by-fold results, not just pooled mean).
3. GPR Feature Reduction (compares 6-feature vs 20-feature GPR).
4. Quantile Calibration Evaluation (reports % coverage and interval width).
5. Minimum Cluster Size Enforcement (falls back to 2 clusters if < 100 rows).
"""

import os
import sys
import pandas as pd
import numpy as np

from try_sequence_model import run_experiment_1
from try_delta_features import run_experiment_2
from try_clustered_model import run_experiment_3
from try_gaussian_process import run_experiment_4
from try_quantile_regression import run_experiment_5


def find_default_round_files():
    base_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    r1_f = os.path.join(base_dir, "Round1 1026-1035", "round1_fusion_dataset.csv")
    r1_b = os.path.join(base_dir, "Round1 1026-1035", "round1_baseline_error.csv")
    r2_f = os.path.join(base_dir, "Round2 1049-1057", "round2_fusion_dataset.csv")
    r2_b = os.path.join(base_dir, "Round2 1049-1057", "round2_baseline_error.csv")
    r3_f = os.path.join(base_dir, "Round3 1105-1111", "round3_fusion_dataset.csv")
    r3_b = os.path.join(base_dir, "Round3 1105-1111", "round3_baseline_error.csv")
    
    files = [r1_f, r1_b, r2_f, r2_b, r3_f, r3_b]
    for f in files:
        if not os.path.exists(f):
            return None
    return files


def main():
    if len(sys.argv) == 7:
        round_files = sys.argv[1:]
    else:
        found = find_default_round_files()
        if found:
            round_files = found
            print("Using default round CSV paths found in data/processed/")
        else:
            print("Error: Could not locate default round files in data/processed/. Please specify paths.")
            sys.exit(1)

    print("==========================================================================")
    print("      BENCHMARKING ADVANCED GNSS EXPERIMENTS (EXISTING DATA)              ")
    print("==========================================================================")

    res1 = run_experiment_1(round_files)
    res2 = run_experiment_2(round_files)
    res3 = run_experiment_3(round_files)
    res4 = run_experiment_4(round_files)
    res5 = run_experiment_5(round_files)

    print("\n\n" + "="*80)
    print("                        SUMMARY OF EXPERIMENT RESULTS                     ")
    print("="*80)

    # Baseline Stage 1 horizontal reference: ~0.852m pooled mean
    print(f"\nSTAGE 1 BASELINE HORIZONTAL REFERENCE: ~0.852 m Pooled Mean")
    print("-" * 80)
    print(f"{'Experiment / Model':<35} | {'Fold 1':<10} | {'Fold 2':<10} | {'Fold 3':<10} | {'Pooled Mean':<12}")
    print("-" * 80)

    def format_row(name, res_dict):
        f1 = f"{res_dict.get('Fold_1', {}).get('model_mean', 0.0):.3f}m"
        f2 = f"{res_dict.get('Fold_2', {}).get('model_mean', 0.0):.3f}m"
        f3 = f"{res_dict.get('Fold_3', {}).get('model_mean', 0.0):.3f}m"
        pooled = f"{res_dict.get('Pooled', {}).get('model_mean', 0.0):.3f}m ({res_dict.get('Pooled', {}).get('improvement_pct', 0.0):+.1f}%)"
        print(f"{name:<35} | {f1:<10} | {f2:<10} | {f3:<10} | {pooled:<12}")

    format_row("Exp 1: Sequence (Lag 1-3 XGB)", res1)
    format_row("Exp 2: Delta Features (XGB)", res2)
    format_row("Exp 3: Env Clustering Model", res3)
    format_row("Exp 4a: GPR (Reduced 6 Feat)", res4["Reduced_6_Features"])
    format_row("Exp 4b: GPR (Full 20 Feat)", res4["Full_All_Features"])

    print("-" * 80)
    print("\nExp 5: Quantile Regression Calibration Bounds:")
    q_cov = res5.get("Pooled", {}).get("actual_coverage_pct", 0.0)
    q_wid = res5.get("Pooled", {}).get("mean_interval_width_m", 0.0)
    print(f"  Target Coverage: 80.0%  |  Actual Empirical Coverage: {q_cov:.1f}%  |  Avg Interval Width: {q_wid:.3f}m")
    
    print("\n" + "="*80)
    print("                    CONSISTENCY & VALIDATION EVALUATION                   ")
    print("="*80)

    # Check fold-by-fold consistency for wins over Stage 1 baseline
    baseline_fold_means = [res1["Fold_1"]["baseline_mean"], res1["Fold_2"]["baseline_mean"], res1["Fold_3"]["baseline_mean"]]
    print(f"Stage 1 Baseline Fold Means: Fold 1={baseline_fold_means[0]:.3f}m, Fold 2={baseline_fold_means[1]:.3f}m, Fold 3={baseline_fold_means[2]:.3f}m")

    for exp_name, rdict in [
        ("Sequence Model", res1),
        ("Delta Features", res2),
        ("Clustered Model", res3),
        ("GPR (Reduced)", res4["Reduced_6_Features"]),
        ("GPR (Full)", res4["Full_All_Features"]),
    ]:
        f_means = [rdict[f"Fold_{idx}"]["model_mean"] for idx in (1, 2, 3)]
        wins = [f_means[k] < baseline_fold_means[k] for k in range(3)]
        n_wins = sum(wins)
        print(f"\n{exp_name}:")
        print(f"  Fold Means: F1={f_means[0]:.3f}m, F2={f_means[1]:.3f}m, F3={f_means[2]:.3f}m")
        if n_wins == 3:
            print("  ==> CONSISTENT WIN across ALL 3 folds! (Genuine signal)")
        elif n_wins > 0:
            print(f"  ==> INCONSISTENT ({n_wins}/3 folds beat baseline). Likely fold-specific noise.")
        else:
            print("  ==> Did not beat baseline on any fold.")


if __name__ == "__main__":
    main()
