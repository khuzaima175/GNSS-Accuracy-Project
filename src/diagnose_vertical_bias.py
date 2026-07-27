"""
diagnose_vertical_bias.py

Ablation check for the Stage 2 result: is the ML model's large vertical
improvement actually just a SYSTEMATIC CONSTANT OFFSET correction (e.g.
antenna phase-center offset, geoid residual -- consistent across all
rounds since it's the same receiver/antenna setup), or is it genuinely
learning per-epoch patterns from the features?

Method: for each leave-one-round-out fold, compute the MEAN SIGNED vertical
residual (truth_height - weighted_height) from the two TRAINING rounds
only, then apply that single constant to the held-out test round's
baseline height. Compare this trivial correction's vertical error to the
full ML model's vertical error (reported by train_fusion_model.py).

If the constant-offset correction gets you close to the same vertical
improvement as the full model, the honest conclusion is: "vertical error
here is dominated by a stable systematic bias, not something that needs
a tree model" -- a SIMPLER, MORE DEFENSIBLE finding for the report, since
a stable physical constant is trustworthy in a way a small-data tree model
is not.

Usage:
    python diagnose_vertical_bias.py \
        round1_fusion_dataset.csv round1_baseline_error.csv \
        round2_fusion_dataset.csv round2_baseline_error.csv \
        round3_fusion_dataset.csv round3_baseline_error.csv
"""

import sys
import numpy as np
import pandas as pd

from train_fusion_model import load_round


def main(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    print("=== Per-round signed vertical residual (truth_height - weighted_height) ===")
    print("(if these are similar in sign and magnitude across rounds, that IS a")
    print(" real systematic bias, not coincidence)\n")
    for idx, df in rounds.items():
        resid = df["truth_height"] - df["weighted_height"]
        print(f"  Round {idx}: mean={resid.mean():+.3f}m  median={resid.median():+.3f}m  "
              f"std={resid.std():.3f}m  (baseline |error| mean was "
              f"{df['weighted_vertical_error_m'].mean():.3f}m)")

    print("\n=== Leave-one-round-out: constant-offset correction only (no ML) ===")
    all_offset_v = []
    for test_idx in sorted(rounds.keys()):
        train_dfs = [rounds[i] for i in rounds if i != test_idx]
        train_resid = pd.concat([df["truth_height"] - df["weighted_height"] for df in train_dfs])
        constant_offset = train_resid.mean()

        test_df = rounds[test_idx]
        corrected_height = test_df["weighted_height"] + constant_offset
        offset_v_err = (corrected_height - test_df["truth_height"]).abs()

        baseline_v = test_df["weighted_vertical_error_m"]
        print(f"\n  Test Round {test_idx}: applied constant offset = {constant_offset:+.3f}m "
              f"(learned from other 2 rounds)")
        print(f"    Baseline vertical mean error:         {baseline_v.mean():.3f} m")
        print(f"    Constant-offset-only vertical mean:   {offset_v_err.mean():.3f} m")
        print(f"    (compare this to train_fusion_model.py's reported ML vertical mean "
              f"for the same round)")
        all_offset_v.append(offset_v_err)

    pooled = pd.concat(all_offset_v)
    print(f"\n=== Pooled constant-offset-only vertical mean error: {pooled.mean():.3f} m ===")
    print("Compare this single number directly to Stage 2's pooled vertical mean (0.666m).")
    print("If they're close, the constant offset explains most of the improvement.")
    print("If ML is meaningfully better than this, it's learning real per-epoch signal.")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python diagnose_vertical_bias.py "
              "round1_fusion_dataset.csv round1_baseline_error.csv "
              "round2_fusion_dataset.csv round2_baseline_error.csv "
              "round3_fusion_dataset.csv round3_baseline_error.csv")
        sys.exit(1)
    main(sys.argv[1:])
