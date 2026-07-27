"""
predict_blind_dataset.py

Applies the finished Stage 1 + Stage 2 hybrid pipeline to an UNLABELED
dataset (the "30km" set, NRTK withheld) -- i.e. real inference, not
evaluation. There is no ground truth here, so no error metrics are
computed; the only output is the corrected position itself.

--------------------------------------------------------------------------
WHY THIS SCRIPT DIFFERS FROM build_hybrid_solution.py
--------------------------------------------------------------------------
build_hybrid_solution.py deliberately trains on only 2 of 3 rounds at a
time (leave-one-round-out), because it needs an honest held-out test round
to measure against. Here there is nothing to hold out -- the 30km set has
no NRTK to score against at all -- so the right move is the opposite: use
ALL THREE labeled rounds to train the vertical correction model, giving it
the most training data possible for this real, unlabeled prediction. This
is the standard practice once cross-validation is done and you move to
actually deploying a model: validate with folds, then retrain on
everything for the final artifact.

--------------------------------------------------------------------------
WHAT THIS SCRIPT PRODUCES
--------------------------------------------------------------------------
blind_dataset_corrected.csv with columns:
    timestamp_utc, final_lat, final_lon, final_height
(the hybrid position estimate: Stage 1 weighted horizontal +
Stage 2 ML-corrected vertical)

No horizontal/vertical/3D error columns are produced, because there is no
truth_lat/lon/height to compare against in this dataset.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python predict_blind_dataset.py \
    round1_fusion_dataset.csv round1_baseline_error.csv \
    round2_fusion_dataset.csv round2_baseline_error.csv \
    round3_fusion_dataset.csv round3_baseline_error.csv \
    blind_spp.csv blind_b2b.csv blind_l5.csv \
    blind_dataset_corrected.csv
"""

import sys
import numpy as np
import pandas as pd

from train_fusion_model import (
    load_round, make_model, FEATURE_COLUMNS, HAVE_XGB,
    latlon_to_local_enu, local_enu_to_latlon,
)
from build_fusion_dataset import horizontal_distance_m, bearing_deg
from build_baseline_estimate import (
    load_full_source, nearest_merge, epoch_variance,
    geodetic_to_ecef, ecef_to_geodetic,
    FALLBACK_STD_M, SPP_FIXED_STD_M,
)


def build_blind_features(spp_csv, b2b_csv, l5_csv, tolerance_seconds=1.0):
    """Same synchronization + delta + dynamics + Stage-1-weighted-baseline
    logic as build_fusion_dataset.py / build_baseline_estimate.py, but with
    NO NRTK stream, since none exists for this dataset. Uses
    build_baseline_estimate.py's loader (keeps std_x/y/z, needed for
    inverse-variance weighting) and its 3-arg nearest_merge."""
    spp = load_full_source(spp_csv, "spp")
    b2b = load_full_source(b2b_csv, "b2b")
    l5 = load_full_source(l5_csv, "l5")

    merged = nearest_merge(spp, b2b, tolerance_seconds)
    merged = nearest_merge(merged, l5, tolerance_seconds)

    before = len(merged)
    merged = merged.dropna(subset=["b2b_lat", "l5_lat"])
    dropped = before - len(merged)
    if dropped:
        print(f"Dropped {dropped} epochs missing a B2B or L5 match within {tolerance_seconds}s.")
    merged = merged.sort_values("timestamp_utc").reset_index(drop=True)

    if len(merged) == 0:
        print("No matched epochs found -- check that SPP/B2B/L5 files are from the same session.")
        sys.exit(1)

    # --- Delta features (same as build_fusion_dataset.py) ---
    merged["d_spp_b2b_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.b2b_lat, r.b2b_lon), axis=1)
    merged["d_spp_l5_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.l5_lat, r.l5_lon), axis=1)
    merged["d_b2b_l5_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.b2b_lat, r.b2b_lon, r.l5_lat, r.l5_lon), axis=1)
    if all(c in merged.columns for c in ["spp_height", "b2b_height", "l5_height"]):
        merged["dv_spp_b2b_m"] = (merged["spp_height"] - merged["b2b_height"]).abs()
        merged["dv_spp_l5_m"] = (merged["spp_height"] - merged["l5_height"]).abs()
        merged["dv_b2b_l5_m"] = (merged["b2b_height"] - merged["l5_height"]).abs()

    # --- Dynamics features (same corrected logic as build_fusion_dataset.py) ---
    lat = merged["spp_lat"].to_numpy()
    lon = merged["spp_lon"].to_numpy()
    t = merged["timestamp_utc"].astype("int64").to_numpy() / 1e9
    dt = np.diff(t)
    dt[dt == 0] = np.nan

    dist = np.array([horizontal_distance_m(lat[i], lon[i], lat[i + 1], lon[i + 1])
                      for i in range(len(lat) - 1)])
    speed = np.insert(dist / dt, 0, np.nan)
    accel = np.insert(np.diff(speed) / dt, 0, np.nan)
    heading = np.insert(
        np.array([bearing_deg(lat[i], lon[i], lat[i + 1], lon[i + 1]) for i in range(len(lat) - 1)]),
        0, np.nan)
    # dh_wrapped and dt are BOTH length n-1 and index-aligned -- divide directly.
    dh_wrapped = ((np.diff(heading) + 180) % 360) - 180
    heading_rate = np.insert(dh_wrapped / dt, 0, np.nan)

    merged["speed_mps"] = speed
    merged["acceleration_mps2"] = accel
    merged["heading_deg"] = heading
    merged["heading_rate_dps"] = heading_rate

    before = len(merged)
    merged = merged.dropna(subset=["speed_mps", "acceleration_mps2", "heading_deg", "heading_rate_dps"])
    if before - len(merged):
        print(f"Dropped {before - len(merged)} rows with no previous epoch for dynamics (expected: first row(s)).")

    # --- Stage 1 weighted baseline (same as build_baseline_estimate.py) ---
    def ecef_cols(prefix):
        if all(c in merged.columns for c in [f"{prefix}_ecef_x", f"{prefix}_ecef_y", f"{prefix}_ecef_z"]):
            return (merged[f"{prefix}_ecef_x"].to_numpy(),
                    merged[f"{prefix}_ecef_y"].to_numpy(),
                    merged[f"{prefix}_ecef_z"].to_numpy())
        x, y, z = geodetic_to_ecef(merged[f"{prefix}_lat"].to_numpy(),
                                    merged[f"{prefix}_lon"].to_numpy(),
                                    merged[f"{prefix}_height"].to_numpy())
        return x, y, z

    spp_x, spp_y, spp_z = ecef_cols("spp")
    b2b_x, b2b_y, b2b_z = ecef_cols("b2b")
    l5_x, l5_y, l5_z = ecef_cols("l5")

    var_spp = np.full(len(merged), SPP_FIXED_STD_M ** 2)
    var_b2b, b2b_per_epoch = epoch_variance(merged, "b2b", FALLBACK_STD_M["b2b"])
    var_l5, l5_per_epoch = epoch_variance(merged, "l5", FALLBACK_STD_M["l5"])
    print(f"B2B weighting: {'per-epoch (std_x/y/z found)' if b2b_per_epoch else 'FALLBACK fixed'}  |  "
          f"L5 weighting: {'per-epoch (std_x/y/z found)' if l5_per_epoch else 'FALLBACK fixed'}")

    w_spp = 1.0 / var_spp
    w_b2b = 1.0 / var_b2b
    w_l5 = 1.0 / var_l5
    w_sum = w_spp + w_b2b + w_l5
    wx = (w_spp * spp_x + w_b2b * b2b_x + w_l5 * l5_x) / w_sum
    wy = (w_spp * spp_y + w_b2b * b2b_y + w_l5 * l5_y) / w_sum
    wz = (w_spp * spp_z + w_b2b * b2b_z + w_l5 * l5_z) / w_sum

    def to_np(v):
        return v.to_numpy() if hasattr(v, "to_numpy") else v

    w_lat, w_lon, w_h = ecef_to_geodetic(to_np(wx), to_np(wy), to_np(wz))
    merged["weighted_lat"], merged["weighted_lon"], merged["weighted_height"] = w_lat, w_lon, w_h

    return merged


def main(args):
    labeled_files = args[:6]
    blind_files = args[6:9]
    output_csv = args[9]

    print("Loading 3 labeled rounds for training...")
    rounds = {}
    for i in range(0, 6, 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(labeled_files[i], labeled_files[i + 1])
    train_df = pd.concat(rounds.values(), ignore_index=True)
    print(f"Training on all {len(train_df)} labeled epochs (pooled, no held-out round -- "
          f"this is the final deployed model, not a validation fold).")

    print("\nBuilding features for the unlabeled blind dataset...")
    blind_df = build_blind_features(blind_files[0], blind_files[1], blind_files[2])
    print(f"Blind dataset: {len(blind_df)} epochs with full feature coverage.")

    print("\nTraining vertical correction model on all labeled data...")
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df["target_up_m"].to_numpy()
    model = make_model()
    if HAVE_XGB:
        n = len(train_df)
        val_size = max(20, int(0.1 * n))
        model.fit(X_train[:-val_size], y_train[:-val_size],
                  eval_set=[(X_train[-val_size:], y_train[-val_size:])], verbose=False)
    else:
        model.fit(X_train, y_train)

    X_blind = blind_df[FEATURE_COLUMNS].to_numpy()
    pred_up = model.predict(X_blind)

    blind_df["final_lat"] = blind_df["weighted_lat"]
    blind_df["final_lon"] = blind_df["weighted_lon"]
    blind_df["final_height"] = blind_df["weighted_height"] + pred_up

    out_cols = ["timestamp_utc", "final_lat", "final_lon", "final_height"]
    blind_df[out_cols].to_csv(output_csv, index=False)

    print(f"\nWrote {len(blind_df)} corrected positions -> {output_csv}")
    print("No error metrics computed (no NRTK ground truth available for this dataset).")
    print("This output represents the pipeline's real-world, label-free prediction.")


if __name__ == "__main__":
    if len(sys.argv) != 11:
        print("Usage: python predict_blind_dataset.py "
              "round1_fusion_dataset.csv round1_baseline_error.csv "
              "round2_fusion_dataset.csv round2_baseline_error.csv "
              "round3_fusion_dataset.csv round3_baseline_error.csv "
              "blind_spp.csv blind_b2b.csv blind_l5.csv "
              "blind_dataset_corrected.csv")
        sys.exit(1)
    main(sys.argv[1:])
