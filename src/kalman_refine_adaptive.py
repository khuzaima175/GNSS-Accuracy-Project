"""
kalman_refine_adaptive.py

ENHANCEMENT: makes the Kalman filter's process noise Q ADAPTIVE, scaling
up during detected turns instead of using one fixed value for the whole
drive (as kalman_refine.py does).

--------------------------------------------------------------------------
WHY FIXED PROCESS NOISE MISSES TURNS
--------------------------------------------------------------------------
The constant-velocity motion model assumes velocity barely changes between
epochs. That's a good approximation on a straight road, but it's WRONG
during a turn -- heading is changing quickly, and a low, fixed process
noise tells the filter "trust the straight-line prediction strongly,"
which makes it LAG behind the car during the turn (the classic Kalman
filter turn-lag problem). Raising Q during turns tells the filter
"distrust your own motion prediction right now, lean on the new
measurement instead" -- exactly when that's the correct thing to do.

--------------------------------------------------------------------------
HOW THE ADAPTIVE PART WORKS
--------------------------------------------------------------------------
We already compute heading_rate_dps (degrees/second of turning) in
build_fusion_dataset.py -- a direct, already-available measure of how
sharply the car is turning RIGHT NOW. Process noise std at each epoch:

    accel_noise_std(t) = BASE_ACCEL_NOISE_STD + TURN_GAIN * |heading_rate_dps(t)|
    (clipped at MAX_ACCEL_NOISE_STD to avoid the filter destabilizing
    during a data glitch that produces an extreme heading-rate spike)

On a straight road (heading_rate ~ 0), this reduces to a LOWER base noise
than the fixed version (more smoothing than before, since we no longer
need one compromise value that also has to handle turns). During a turn,
noise rises automatically, in proportion to how sharp the turn is.

--------------------------------------------------------------------------
INPUTS (two files now, not one)
--------------------------------------------------------------------------
  <baseline_error_csv>  -- from build_baseline_estimate.py (weighted
                           position + truth, for evaluation)
  <fusion_dataset_csv>  -- from build_fusion_dataset.py (has
                           heading_rate_dps, merged in on timestamp_utc)

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python kalman_refine_adaptive.py round1_baseline_error.csv round1_fusion_dataset.csv round1_kalman_adaptive_error.csv
"""

import sys
import numpy as np
import pandas as pd

from kalman_refine import (
    horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon,
)

BASE_ACCEL_NOISE_STD = 1.0   # m/s^2, used when the car is going straight
TURN_GAIN = 0.15             # m/s^2 added per (deg/s) of heading rate
MAX_ACCEL_NOISE_STD = 10.0   # safety clip, in case of a heading-rate glitch


def kalman_filter_track_adaptive(east, north, up, r_var, dt_arr, accel_noise_std_arr):
    """Same constant-velocity Kalman filter as kalman_refine.py, except Q
    is rebuilt every step using accel_noise_std_arr[i] instead of one
    fixed constant."""
    n = len(east)
    x = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P = np.eye(6) * 10.0
    H = np.zeros((3, 6))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    out_e = np.zeros(n); out_n = np.zeros(n); out_u = np.zeros(n)
    out_e[0], out_n[0], out_u[0] = east[0], north[0], up[0]

    for i in range(1, n):
        dt = dt_arr[i]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0

        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt

        q = accel_noise_std_arr[i] ** 2  # <-- the only change from kalman_refine.py
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        Q = np.zeros((6, 6))
        for pos_idx, vel_idx in [(0, 3), (1, 4), (2, 5)]:
            Q[pos_idx, pos_idx] = dt4 / 4 * q
            Q[pos_idx, vel_idx] = dt3 / 2 * q
            Q[vel_idx, pos_idx] = dt3 / 2 * q
            Q[vel_idx, vel_idx] = dt2 * q

        x = F @ x
        P = F @ P @ F.T + Q

        z = np.array([east[i], north[i], up[i]])
        R = np.eye(3) * max(r_var[i], 1e-6)

        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(6) - K @ H) @ P

        out_e[i], out_n[i], out_u[i] = x[0], x[1], x[2]

    return out_e, out_n, out_u


def refine_round(baseline_csv, fusion_csv, output_csv):
    df = pd.read_csv(baseline_csv, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    fusion = pd.read_csv(fusion_csv, parse_dates=["timestamp_utc"])
    if "heading_rate_dps" not in fusion.columns:
        print("ERROR: heading_rate_dps not found in the fusion dataset CSV.")
        sys.exit(1)

    df = df.merge(fusion[["timestamp_utc", "heading_rate_dps"]], on="timestamp_utc", how="left")
    missing = df["heading_rate_dps"].isna().sum()
    if missing:
        print(f"  Note: {missing} epochs had no heading_rate_dps match -- filling with 0 "
              f"(treated as 'going straight', the conservative default).")
        df["heading_rate_dps"] = df["heading_rate_dps"].fillna(0.0)

    ref_lat = df["weighted_lat"].iloc[0]
    ref_lon = df["weighted_lon"].iloc[0]
    ref_height = df["weighted_height"].iloc[0]

    east, north, up = latlon_to_local_enu(
        df["weighted_lat"].to_numpy(), df["weighted_lon"].to_numpy(), df["weighted_height"].to_numpy(),
        ref_lat, ref_lon, ref_height,
    )

    dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)

    accel_noise_std_arr = np.clip(
        BASE_ACCEL_NOISE_STD + TURN_GAIN * df["heading_rate_dps"].abs().to_numpy(),
        BASE_ACCEL_NOISE_STD, MAX_ACCEL_NOISE_STD,
    )
    print(f"  Adaptive noise range this round: {accel_noise_std_arr.min():.2f} to "
          f"{accel_noise_std_arr.max():.2f} m/s^2 (base={BASE_ACCEL_NOISE_STD}, "
          f"fixed-version default was 2.0)")

    if all(c in df.columns for c in ["b2b_std_x", "b2b_std_y", "b2b_std_z",
                                      "l5_std_x", "l5_std_y", "l5_std_z"]):
        var_b2b = (df["b2b_std_x"] ** 2 + df["b2b_std_y"] ** 2 + df["b2b_std_z"] ** 2) / 3.0
        var_l5 = (df["l5_std_x"] ** 2 + df["l5_std_y"] ** 2 + df["l5_std_z"] ** 2) / 3.0
        var_combined = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6))
        r_var = var_combined.to_numpy()
        print("  Measurement noise: derived from per-epoch B2B/L5 std_x/y/z.")
    else:
        fallback_var = (df["weighted_horizontal_error_m"].std()) ** 2
        r_var = np.full(len(df), max(fallback_var, 0.01))
        print("  Measurement noise: FALLBACK constant (std_x/y/z not found).")

    f_east, f_north, f_up = kalman_filter_track_adaptive(east, north, up, r_var, dt_arr, accel_noise_std_arr)

    f_lat, f_lon, f_height = local_enu_to_latlon(f_east, f_north, f_up, ref_lat, ref_lon, ref_height)
    df["kalman_adaptive_lat"], df["kalman_adaptive_lon"], df["kalman_adaptive_height"] = f_lat, f_lon, f_height

    df["kalman_adaptive_horizontal_error_m"] = df.apply(
        lambda r: horizontal_distance_m(r.kalman_adaptive_lat, r.kalman_adaptive_lon, r.truth_lat, r.truth_lon), axis=1)
    df["kalman_adaptive_vertical_error_m"] = (df["kalman_adaptive_height"] - df["truth_height"]).abs()

    df.to_csv(output_csv, index=False)

    kh = df["kalman_adaptive_horizontal_error_m"]
    kv = df["kalman_adaptive_vertical_error_m"]
    bh = df["weighted_horizontal_error_m"]
    bv = df["weighted_vertical_error_m"]

    print(f"\n  Stage 1 baseline        -- horiz mean: {bh.mean():.3f}  vert mean: {bv.mean():.3f}")
    print(f"  Adaptive Kalman-refined -- horiz mean: {kh.mean():.3f}  vert mean: {kv.mean():.3f}")
    print(f"  Horizontal change: {100*(1 - kh.mean()/bh.mean()):+.1f}%   "
          f"Vertical change: {100*(1 - kv.mean()/bv.mean()):+.1f}%")

    # Specifically check performance during high-turn-rate epochs, since
    # that's the exact scenario this enhancement targets.
    turning = df["heading_rate_dps"].abs() > df["heading_rate_dps"].abs().quantile(0.90)
    if turning.sum() > 0:
        print(f"\n  During the sharpest 10% of turns (n={turning.sum()}):")
        print(f"    Stage 1 baseline horiz mean: {bh[turning].mean():.3f}")
        print(f"    Adaptive Kalman horiz mean:  {kh[turning].mean():.3f}")

    print(f"\n  -> {output_csv}")
    return df


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python kalman_refine_adaptive.py <baseline_error_csv> <fusion_dataset_csv> <output_csv>")
        sys.exit(1)
    refine_round(sys.argv[1], sys.argv[2], sys.argv[3])
