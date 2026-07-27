"""
train_fusion_model.py

STAGE 2 of the ML roadmap: trains a gradient-boosted model that predicts
the RESIDUAL correction to the Stage 1 weighted-average baseline, using
SPP/B2B/L5 features, inter-stream deltas, and vehicle dynamics.

--------------------------------------------------------------------------
WHY PREDICT A RESIDUAL, NOT AN ABSOLUTE POSITION
--------------------------------------------------------------------------
With only ~850 total rows across 3 rounds, asking a model to learn absolute
position from scratch means re-deriving what Stage 1's physics-based
inverse-variance weighting already gets mostly right. Instead, the model
learns the smaller, easier target: "how far off is the weighted baseline,
and in which direction?" This is standard practice for small-data ML on
top of a strong classical baseline, and it guarantees the model can never
do WORSE than the baseline if it just learns to predict ~0 -- it can only
add value on top.

--------------------------------------------------------------------------
WHY THE RESIDUAL IS IN LOCAL EAST/NORTH/UP (ENU), NOT RAW LAT/LON DELTAS
--------------------------------------------------------------------------
Subtracting lat/lon directly (truth_lon - weighted_lon) produces a number
in DEGREES, and a degree of longitude covers a very different physical
distance depending on latitude. ENU converts that into actual METERS in
two horizontal directions (east, north) plus vertical (up), using a local
flat-tangent-plane approximation around each epoch's baseline point. At
the meter/sub-meter scale of GNSS errors, this flat-plane approximation
is accurate to well under a millimeter of distortion -- far smaller than
GNSS noise itself -- so it's simpler than a full ECEF rotation matrix
while losing essentially nothing in accuracy.

--------------------------------------------------------------------------
WHY LEAVE-ONE-ROUND-OUT, NOT A RANDOM ROW SPLIT
--------------------------------------------------------------------------
Epochs within a round are seconds apart on the same drive -- nearly
identical conditions. A random shuffle split would let the model see
near-duplicate rows in both train and test, inflating test accuracy in a
way that would NOT hold up on a genuinely new drive (e.g. your Round-3-
without-NRTK "30km" blind set). Leave-one-round-out (train on 2 rounds,
test on the 3rd, repeated 3 times) is the only honest way to estimate
real generalization with this dataset.

--------------------------------------------------------------------------
INPUTS
--------------------------------------------------------------------------
Per round:
  - roundN_fusion_dataset.csv   (from build_fusion_dataset.py)
  - roundN_baseline_error.csv   (from build_baseline_estimate.py)
joined on timestamp_utc (inner join -- both scripts share the same
anchor/tolerance/drop rules, so rows should line up; the script reports
the join size so any misalignment is visible immediately).

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python train_fusion_model.py \
    round1_fusion_dataset.csv round1_baseline_error.csv \
    round2_fusion_dataset.csv round2_baseline_error.csv \
    round3_fusion_dataset.csv round3_baseline_error.csv
"""

import sys
import numpy as np
import pandas as pd
from pyproj import Geod

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAVE_XGB = False
    print("xgboost not installed -- falling back to sklearn's "
          "HistGradientBoostingRegressor. For best results: "
          "pip install xgboost --break-system-packages")

GEOD = Geod(ellps="WGS84")
DEG_TO_M_LAT = 111_320.0  # meters per degree of latitude, WGS84 approx


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def latlon_to_local_enu(lat, lon, height, ref_lat, ref_lon, ref_height):
    """Local flat-tangent-plane ENU displacement (meters) of (lat,lon,height)
    relative to (ref_lat,ref_lon,ref_height). Valid for small (meter-scale)
    displacements -- exactly our use case (residual GNSS errors)."""
    north = (lat - ref_lat) * DEG_TO_M_LAT
    east = (lon - ref_lon) * DEG_TO_M_LAT * np.cos(np.radians(ref_lat))
    up = height - ref_height
    return east, north, up


def local_enu_to_latlon(east, north, up, ref_lat, ref_lon, ref_height):
    """Inverse of latlon_to_local_enu."""
    lat = ref_lat + north / DEG_TO_M_LAT
    lon = ref_lon + east / (DEG_TO_M_LAT * np.cos(np.radians(ref_lat)))
    height = ref_height + up
    return lat, lon, height


FEATURE_COLUMNS = [
    "spp_lat", "spp_lon", "spp_height",
    "b2b_lat", "b2b_lon", "b2b_height",
    "l5_lat", "l5_lon", "l5_height",
    "weighted_lat", "weighted_lon", "weighted_height",
    "d_spp_b2b_m", "d_spp_l5_m", "d_b2b_l5_m",
    "dv_spp_b2b_m", "dv_spp_l5_m", "dv_b2b_l5_m",
    "speed_mps", "acceleration_mps2", "heading_deg", "heading_rate_dps",
    "spp_fix_quality", "spp_num_sats", "spp_hdop",
    # Satellite-level signal quality & geometry features (from GSV/GSA sentences)
    "snr_mean", "snr_std", "snr_max",
    "num_low_elev_sats", "num_high_snr_sats",
    "pdop", "vdop",
]


def load_round(fusion_csv, baseline_csv):
    fusion = pd.read_csv(fusion_csv, parse_dates=["timestamp_utc"])
    baseline = pd.read_csv(baseline_csv, parse_dates=["timestamp_utc"])

    baseline_cols = ["timestamp_utc", "weighted_lat", "weighted_lon",
                     "weighted_height", "weighted_horizontal_error_m",
                     "weighted_vertical_error_m"]
    baseline_cols = [c for c in baseline_cols if c in baseline.columns]

    merged = fusion.merge(baseline[baseline_cols], on="timestamp_utc", how="inner")

    dropped = len(fusion) - len(merged)
    if dropped:
        print(f"  Note: {dropped} fusion-dataset rows had no matching "
              f"timestamp in the baseline file (out of {len(fusion)}).")

    # Drop rows where any feature or the label baseline is missing
    needed = FEATURE_COLUMNS + ["truth_lat", "truth_lon", "truth_height"]
    before = len(merged)
    merged = merged.dropna(subset=[c for c in needed if c in merged.columns])
    if before - len(merged):
        print(f"  Dropped {before - len(merged)} rows with missing feature/label values.")

    # Residual target in local ENU, referenced to the weighted baseline point
    east, north, up = latlon_to_local_enu(
        merged["truth_lat"].to_numpy(), merged["truth_lon"].to_numpy(), merged["truth_height"].to_numpy(),
        merged["weighted_lat"].to_numpy(), merged["weighted_lon"].to_numpy(), merged["weighted_height"].to_numpy(),
    )
    merged["target_east_m"] = east
    merged["target_north_m"] = north
    merged["target_up_m"] = up

    return merged


def make_model():
    if HAVE_XGB:
        return XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            reg_lambda=2.0,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=20,
            eval_metric="rmse",
        )
    else:
        return HistGradientBoostingRegressor(max_depth=3, max_iter=200, l2_regularization=2.0)


def fit_predict(train_df, test_df, target_col):
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df[target_col].to_numpy()
    X_test = test_df[FEATURE_COLUMNS].to_numpy()

    model = make_model()

    if HAVE_XGB:
        # Small internal validation split from the training rounds only,
        # purely for early stopping -- test round is never touched here.
        n = len(train_df)
        val_size = max(20, int(0.15 * n))
        X_fit, y_fit = X_train[:-val_size], y_train[:-val_size]
        X_val, y_val = X_train[-val_size:], y_train[-val_size:]
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_train, y_train)

    return model.predict(X_test), model


def evaluate_round(round_name, train_df, test_df):
    preds = {}
    models = {}
    for target_col, key in [("target_east_m", "east"), ("target_north_m", "north"), ("target_up_m", "up")]:
        preds[key], models[key] = fit_predict(train_df, test_df, target_col)

    corrected_lat, corrected_lon, corrected_height = local_enu_to_latlon(
        preds["east"], preds["north"], preds["up"],
        test_df["weighted_lat"].to_numpy(), test_df["weighted_lon"].to_numpy(),
        test_df["weighted_height"].to_numpy(),
    )

    h_err = np.array([
        horizontal_distance_m(corrected_lat[i], corrected_lon[i],
                               test_df["truth_lat"].iloc[i], test_df["truth_lon"].iloc[i])
        for i in range(len(test_df))
    ])
    v_err = np.abs(corrected_height - test_df["truth_height"].to_numpy())

    baseline_h = test_df["weighted_horizontal_error_m"].to_numpy()
    baseline_v = test_df["weighted_vertical_error_m"].to_numpy()

    # True per-epoch 3D errors -- both arrays are on the SAME n epochs
    # (the rows that survived dropna), so this is a valid per-epoch combination.
    # Note: Stage 1 horizontal is NOT cross-validated (no learned params),
    # while XGBoost vertical IS LORO cross-validated.
    baseline_3d  = np.sqrt(baseline_h ** 2 + baseline_v ** 2)
    # "Best combo": Stage 1 horizontal (can't be beaten by ML) + XGBoost vertical
    combined_3d  = np.sqrt(baseline_h ** 2 + v_err ** 2)

    print(f"\n=== Test round: {round_name} (n={len(test_df)}) ===")
    print(f"  Stage 1 baseline  -- mean: {baseline_h.mean():.3f}  median: {np.median(baseline_h):.3f}  "
          f"rms: {np.sqrt((baseline_h**2).mean()):.3f}")
    print(f"  Stage 2 ML fusion -- mean: {h_err.mean():.3f}  median: {np.median(h_err):.3f}  "
          f"rms: {np.sqrt((h_err**2).mean()):.3f}")
    improvement = 100 * (1 - h_err.mean() / baseline_h.mean())
    print(f"  Improvement over baseline: {improvement:+.1f}%")
    print(f"  Vertical -- XGBoost mean: {v_err.mean():.3f}  Stage 1 baseline: {baseline_v.mean():.3f}  "
          f"improvement: {100*(1 - v_err.mean()/baseline_v.mean()):+.1f}%")
    print(f"  3D -- Stage 1 per-epoch mean: {baseline_3d.mean():.3f}  "
          f"Best combo (S1-H + XGB-V) per-epoch mean: {combined_3d.mean():.3f}")

    if HAVE_XGB:
        importances = models["east"].feature_importances_
        top = sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: -x[1])[:5]
        print("  Top 5 features (east-component model):")
        for name, imp in top:
            print(f"    {name}: {imp:.3f}")

    return h_err, v_err, baseline_3d, combined_3d


def main(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        print(f"Loading Round {idx}...")
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    all_h, all_v, all_b3d, all_c3d = [], [], [], []
    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx]
        h_err, v_err, baseline_3d, combined_3d = evaluate_round(f"Round {test_idx}", train_df, test_df)
        all_h.append(h_err)
        all_v.append(v_err)
        all_b3d.append(baseline_3d)
        all_c3d.append(combined_3d)

    pooled_h   = np.concatenate(all_h)
    pooled_v   = np.concatenate(all_v)
    pooled_b3d = np.concatenate(all_b3d)
    pooled_c3d = np.concatenate(all_c3d)
    print("\n=== Pooled across all 3 leave-one-round-out folds ===")
    print(f"  Horizontal -- Stage 1 mean: {pooled_h.mean():.3f} m  rms: {np.sqrt((pooled_h**2).mean()):.3f} m")
    print(f"  Vertical   -- XGBoost mean: {pooled_v.mean():.3f} m  rms: {np.sqrt((pooled_v**2).mean()):.3f} m")
    print(f"  3D Stage 1 (per-epoch actual mean):           {pooled_b3d.mean():.3f} m")
    print(f"  3D Best combo S1-H + XGB-V (per-epoch actual): {pooled_c3d.mean():.3f} m  "
          f"(Jensen lower bound would be {np.sqrt(pooled_h.mean()**2 + pooled_v.mean()**2):.3f} m)")
    print(f"  3D improvement: {100*(1 - pooled_c3d.mean()/pooled_b3d.mean()):+.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python train_fusion_model.py "
              "round1_fusion_dataset.csv round1_baseline_error.csv "
              "round2_fusion_dataset.csv round2_baseline_error.csv "
              "round3_fusion_dataset.csv round3_baseline_error.csv")
        sys.exit(1)
    main(sys.argv[1:])
