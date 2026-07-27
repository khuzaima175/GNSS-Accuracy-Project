"""
build_hybrid_solution.py

STAGE 3 / FINAL MODEL: combines Stage 1's weighted-average horizontal
position (proven best for East/North per the diagnostics) with Stage 2's
ML-corrected vertical position (proven best for Up, and confirmed to be
real learned signal, not a disguised constant offset).

For each epoch:
    final_lat, final_lon   = weighted_lat, weighted_lon   (Stage 1, unchanged)
    final_height            = weighted_height + ML-predicted vertical residual (Stage 2)

Evaluation is still leave-one-round-out (train vertical model on 2 rounds,
predict the 3rd), so these numbers are honest generalization estimates,
matching the methodology used throughout Stage 1/2.

Only the "up" component model is trained here -- there is no reason to
train east/north models, since Stage 1 already wins there; training and
then discarding them would just waste a fold's worth of tuning risk.

--------------------------------------------------------------------------
OUTPUT
--------------------------------------------------------------------------
1. Per-round CSV: roundN_hybrid_error.csv (final_lat/lon/height + errors)
2. Console summary table in the same style as README Section 11.1
   (Raw SPP / B2B / L5 / Hybrid Model, horizontal + vertical mean error),
   plus a combined 3D error column.

Usage:
    python build_hybrid_solution.py \
        round1_fusion_dataset.csv round1_baseline_error.csv \
        round2_fusion_dataset.csv round2_baseline_error.csv \
        round3_fusion_dataset.csv round3_baseline_error.csv
"""

import sys
import os
import numpy as np
import pandas as pd
from pyproj import Geod

from train_fusion_model import load_round, make_model, FEATURE_COLUMNS, HAVE_XGB

GEOD = Geod(ellps="WGS84")

# Reference numbers from README Section 5, for the final comparison table.
# (Mean horizontal / vertical error, averaged across the published per-round
# ranges, just for a single reference row -- your per-round CSVs have the
# exact per-round numbers if you want those instead.)
REFERENCE_ROWS = {
    "SPP (raw)":        {"h": 10.89, "v": 5.19},
    "B2B (BeiDou)":     {"h": 1.40,  "v": 2.28},
    "L5 (dual-freq)":   {"h": 0.92,  "v": 1.45},
}


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def fit_predict_vertical(train_df, test_df):
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df["target_up_m"].to_numpy()
    X_test = test_df[FEATURE_COLUMNS].to_numpy()

    model = make_model()
    if HAVE_XGB:
        n = len(train_df)
        val_size = max(20, int(0.15 * n))
        X_fit, y_fit = X_train[:-val_size], y_train[:-val_size]
        X_val, y_val = X_train[-val_size:], y_train[-val_size:]
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_train, y_train)

    return model.predict(X_test)


def main(round_files):
    rounds = {}
    base_dirs = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])
        base_dirs[idx] = os.path.dirname(round_files[i + 1])

    all_h, all_v = [], []

    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx].copy()

        pred_up = fit_predict_vertical(train_df, test_df)

        # Horizontal stays exactly as Stage 1's weighted baseline (no change).
        test_df["final_lat"] = test_df["weighted_lat"]
        test_df["final_lon"] = test_df["weighted_lon"]
        test_df["final_height"] = test_df["weighted_height"] + pred_up

        test_df["hybrid_horizontal_error_m"] = test_df["weighted_horizontal_error_m"]  # unchanged
        test_df["hybrid_vertical_error_m"] = (test_df["final_height"] - test_df["truth_height"]).abs()
        test_df["hybrid_3d_error_m"] = np.sqrt(
            test_df["hybrid_horizontal_error_m"] ** 2 + test_df["hybrid_vertical_error_m"] ** 2
        )

        out_dir = base_dirs.get(test_idx, ".")
        out_path = os.path.join(out_dir, f"round{test_idx}_hybrid_error.csv")
        test_df.to_csv(out_path, index=False)

        h = test_df["hybrid_horizontal_error_m"]
        v = test_df["hybrid_vertical_error_m"]
        d3 = test_df["hybrid_3d_error_m"]
        print(f"Round {test_idx}: horiz mean {h.mean():.3f}m | vert mean {v.mean():.3f}m | "
              f"3D mean {d3.mean():.3f}m  -> {out_path}")

        all_h.append(h)
        all_v.append(v)

    pooled_h = pd.concat(all_h)
    pooled_v = pd.concat(all_v)
    pooled_3d = np.sqrt(pooled_h ** 2 + pooled_v ** 2)

    print("\n" + "=" * 72)
    print("FINAL BENCHMARK TABLE (pooled, leave-one-round-out)")
    print("=" * 72)
    header = f"{'Configuration':<22}{'Horiz Mean (m)':>16}{'Vert Mean (m)':>16}{'3D Mean (m)':>14}"
    print(header)
    print("-" * len(header))
    for name, vals in REFERENCE_ROWS.items():
        d3_ref = np.sqrt(vals["h"] ** 2 + vals["v"] ** 2)
        print(f"{name:<22}{vals['h']:>16.3f}{vals['v']:>16.3f}{d3_ref:>14.3f}")
    print(f"{'Hybrid (Stage1+2)':<22}{pooled_h.mean():>16.3f}{pooled_v.mean():>16.3f}{pooled_3d.mean():>14.3f}")
    print("=" * 72)

    improvement_vs_l5 = 100 * (1 - pooled_3d.mean() / np.sqrt(
        REFERENCE_ROWS["L5 (dual-freq)"]["h"] ** 2 + REFERENCE_ROWS["L5 (dual-freq)"]["v"] ** 2))
    print(f"\nHybrid 3D error vs. best single source (L5): {improvement_vs_l5:+.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python build_hybrid_solution.py "
              "round1_fusion_dataset.csv round1_baseline_error.csv "
              "round2_fusion_dataset.csv round2_baseline_error.csv "
              "round3_fusion_dataset.csv round3_baseline_error.csv")
        sys.exit(1)
    main(sys.argv[1:])
