"""
try_ridge_horizontal.py

Tests whether a much simpler model (Ridge regression: linear, heavily
regularized) can do what XGBoost couldn't -- add a genuine improvement to
Stage 1's horizontal position, instead of overfitting on ~560 rows.

--------------------------------------------------------------------------
WHY RIDGE, SPECIFICALLY
--------------------------------------------------------------------------
Ridge regression is ordinary linear regression with an added penalty that
shrinks coefficients toward zero unless the data strongly supports them.
This makes it very hard to overfit small datasets -- the opposite failure
mode from decision trees, which can carve out a split to fit almost any
small quirk in the training rows. If XGBoost lost to Stage 1 because there
just isn't a threshold-shaped pattern left in horizontal error (see
conversation), Ridge is the natural next thing to try: it can only find
smooth, linear relationships, which is a much more conservative bet given
how little data we have.

Same features, same residual target (east/north displacement from Stage 1
baseline to truth), same leave-one-round-out evaluation as
train_fusion_model.py -- only the model class changes, so this is a fair,
apples-to-apples comparison.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python try_ridge_horizontal.py \
    round1_fusion_dataset.csv round1_baseline_error.csv \
    round2_fusion_dataset.csv round2_baseline_error.csv \
    round3_fusion_dataset.csv round3_baseline_error.csv
"""

import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from pyproj import Geod

from train_fusion_model import load_round, FEATURE_COLUMNS, local_enu_to_latlon

GEOD = Geod(ellps="WGS84")


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def fit_predict_ridge(train_df, test_df, target_col):
    # Scaling matters for Ridge (unlike trees) -- features are on very
    # different scales (lat/lon in degrees vs. speed in m/s vs. deltas in
    # meters), and Ridge's penalty treats all coefficients the same way,
    # so unscaled features would be penalized unfairly.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS].to_numpy())
    X_test = scaler.transform(test_df[FEATURE_COLUMNS].to_numpy())
    y_train = train_df[target_col].to_numpy()

    # RidgeCV automatically picks the regularization strength via internal
    # cross-validation on the training data -- no manual tuning needed,
    # and it errs toward MORE regularization (safer) when in doubt.
    model = RidgeCV(alphas=np.logspace(-2, 4, 30))
    model.fit(X_train, y_train)
    return model.predict(X_test), model


def evaluate_round(round_name, train_df, test_df):
    pred_east, model_e = fit_predict_ridge(train_df, test_df, "target_east_m")
    pred_north, model_n = fit_predict_ridge(train_df, test_df, "target_north_m")

    corrected_lat, corrected_lon, _ = local_enu_to_latlon(
        pred_east, pred_north, np.zeros(len(test_df)),
        test_df["weighted_lat"].to_numpy(), test_df["weighted_lon"].to_numpy(),
        test_df["weighted_height"].to_numpy(),
    )

    h_err = np.array([
        horizontal_distance_m(corrected_lat[i], corrected_lon[i],
                               test_df["truth_lat"].iloc[i], test_df["truth_lon"].iloc[i])
        for i in range(len(test_df))
    ])
    baseline_h = test_df["weighted_horizontal_error_m"].to_numpy()

    print(f"\n=== Test round: {round_name} (n={len(test_df)}) ===")
    print(f"  Stage 1 baseline      -- mean: {baseline_h.mean():.3f}  rms: {np.sqrt((baseline_h**2).mean()):.3f}")
    print(f"  Ridge-corrected       -- mean: {h_err.mean():.3f}  rms: {np.sqrt((h_err**2).mean()):.3f}")
    change = 100 * (1 - h_err.mean() / baseline_h.mean())
    print(f"  Change vs baseline: {change:+.1f}%  (positive = Ridge helped)")
    print(f"  Ridge alpha chosen (east/north): {model_e.alpha_:.3f} / {model_n.alpha_:.3f}  "
          f"(higher alpha = model leaned toward predicting ~0 correction, i.e. 'no real pattern found')")

    return h_err


def main(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    all_h = []
    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx]
        h_err = evaluate_round(f"Round {test_idx}", train_df, test_df)
        all_h.append(h_err)

    pooled = np.concatenate(all_h)
    print("\n=== Pooled across all 3 folds ===")
    print(f"  Ridge-corrected horizontal mean: {pooled.mean():.3f} m")
    print(f"  RMS: {np.sqrt((pooled**2).mean()):.3f} m")
    print("  Compare directly to Stage 1's 0.852m and XGBoost's 1.014m (pooled).")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python try_ridge_horizontal.py "
              "round1_fusion_dataset.csv round1_baseline_error.csv "
              "round2_fusion_dataset.csv round2_baseline_error.csv "
              "round3_fusion_dataset.csv round3_baseline_error.csv")
        sys.exit(1)
    main(sys.argv[1:])
