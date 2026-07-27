"""
kalman_refine.py

TIER 1 REFINEMENT: applies a constant-velocity Kalman filter across
consecutive epochs, using Stage 1's weighted-average position (and its
own per-epoch confidence) as the measurement input at each step.

--------------------------------------------------------------------------
WHY THIS IS DIFFERENT FROM EVERYTHING SO FAR
--------------------------------------------------------------------------
Every method up to now (weighted average, XGBoost residual) treats each
epoch independently -- it never uses "where the car was a second ago" as
information. A Kalman filter is fundamentally different: it predicts
forward using the vehicle's estimated velocity, then blends that
prediction with the new measurement, weighted by how confident each one
is. This smooths out noise that's uncorrelated across time (most GNSS
jitter) while still tracking real motion, and it is the one Tier-1 lever
that adds genuinely new information the ML model structurally cannot use
(since ML here only sees single-epoch snapshots + local dynamics, not a
running state estimate).

--------------------------------------------------------------------------
STATE, MEASUREMENT, AND NOISE MODEL
--------------------------------------------------------------------------
State x = [east, north, up, v_east, v_north, v_up]   (local ENU meters, m/s)
  - Constant-velocity model: position predicts forward using current
    velocity estimate; velocity is assumed roughly constant between
    epochs (a good enough approximation at ~1Hz for a car, not a
    fighter jet).

Measurement z = [east, north, up] from Stage 1's weighted-average
position (NOT raw SPP/B2B/L5 -- this filter is a refinement on top of
Stage 1, not a competing re-fusion of the three raw streams).

Measurement noise R = derived from Stage 1's own combined confidence at
that epoch: R = 1 / (w_spp + w_b2b + w_l5), i.e. the Kalman filter
inherits Stage 1's per-epoch trust level instead of needing a separate
tuning parameter.

Process noise Q: the one real tunable here. Set from a physically
motivated assumption about typical vehicle acceleration noise
(ACCEL_NOISE_STD, default 2.0 m/s^2) via the standard discretized
constant-velocity Q matrix. Lower Q = trust the motion model more
(smoother, but slower to react to real turns); higher Q = trust new
measurements more (faster reacting, closer to Stage 1 alone). Worth
experimenting with this value directly if results are underwhelming.

--------------------------------------------------------------------------
COORDINATE FRAME
--------------------------------------------------------------------------
All filtering happens in a LOCAL ENU frame anchored to each round's first
epoch (a flat-tangent-plane approximation, same justification as
train_fusion_model.py's residual target: valid to well under a
millimeter of distortion at these distances/scales). Results are
converted back to lat/lon/height only for reporting/error computation.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python kalman_refine.py round1_baseline_error.csv round1_kalman_error.csv
(run once per round; each round is filtered independently -- a Kalman
filter should never carry state across a gap between separate drives)
"""

import sys
import numpy as np
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")
DEG_TO_M_LAT = 111_320.0

ACCEL_NOISE_STD = 2.0  # m/s^2 -- the one tunable process-noise parameter


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def latlon_to_local_enu(lat, lon, height, ref_lat, ref_lon, ref_height):
    north = (lat - ref_lat) * DEG_TO_M_LAT
    east  = (lon - ref_lon) * DEG_TO_M_LAT * np.cos(np.radians(ref_lat))
    up    = height - ref_height
    return east, north, up


def local_enu_to_latlon(east, north, up, ref_lat, ref_lon, ref_height):
    lat    = ref_lat + north / DEG_TO_M_LAT
    lon    = ref_lon + east  / (DEG_TO_M_LAT * np.cos(np.radians(ref_lat)))
    height = ref_height + up
    return lat, lon, height


def kalman_filter_track(east, north, up, r_var, dt_arr):
    """Constant-velocity Kalman filter over one round's epochs.

    east, north, up : arrays of Stage 1 weighted-baseline positions (m,
        local ENU, already referenced to the round's first epoch)
    r_var : array of per-epoch measurement variance (from Stage 1's
        combined inverse-variance weight)
    dt_arr : array of time deltas (seconds) between consecutive epochs
        (dt_arr[0] is unused / can be anything, since there is no
        "previous" epoch to predict from at the first step)

    Returns: filtered_east, filtered_north, filtered_up (arrays)
    """
    n = len(east)
    # State: [e, n, u, ve, vn, vu]
    x = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P = np.eye(6) * 10.0  # initial uncertainty, fairly loose

    H = np.zeros((3, 6))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0  # measurement only observes position

    out_e = np.zeros(n)
    out_n = np.zeros(n)
    out_u = np.zeros(n)
    out_e[0], out_n[0], out_u[0] = east[0], north[0], up[0]

    for i in range(1, n):
        dt = dt_arr[i]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0  # guard against duplicate/bad timestamps

        # --- Predict ---
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt

        q = ACCEL_NOISE_STD ** 2
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        Q = np.zeros((6, 6))
        for pos_idx, vel_idx in [(0, 3), (1, 4), (2, 5)]:
            Q[pos_idx, pos_idx] = dt4 / 4 * q
            Q[pos_idx, vel_idx] = dt3 / 2 * q
            Q[vel_idx, pos_idx] = dt3 / 2 * q
            Q[vel_idx, vel_idx] = dt2 * q

        x = F @ x
        P = F @ P @ F.T + Q

        # --- Update ---
        z = np.array([east[i], north[i], up[i]])
        R = np.eye(3) * max(r_var[i], 1e-6)  # guard against zero-variance blowup

        y = z - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(6) - K @ H) @ P

        out_e[i], out_n[i], out_u[i] = x[0], x[1], x[2]

    return out_e, out_n, out_u


def refine_round(baseline_csv, output_csv):
    df = pd.read_csv(baseline_csv, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    ref_lat    = df["weighted_lat"].iloc[0]
    ref_lon    = df["weighted_lon"].iloc[0]
    ref_height = df["weighted_height"].iloc[0]

    east, north, up = latlon_to_local_enu(
        df["weighted_lat"].to_numpy(),
        df["weighted_lon"].to_numpy(),
        df["weighted_height"].to_numpy(),
        ref_lat, ref_lon, ref_height,
    )

    # IMPORTANT: do NOT use .astype("int64")/1e9 -- that assumes nanosecond
    # resolution, which pandas 2.0+ no longer guarantees (it uses microsecond
    # by default, making every dt 1000x too small). .dt.total_seconds() is
    # resolution-independent and always correct.
    dt_arr = np.insert(
        df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0
    )

    # Per-epoch measurement variance: inherit Stage 1's own combined
    # confidence. If build_baseline_estimate.py's per-epoch std columns
    # made it into this CSV, use them; otherwise fall back to a constant
    # variance derived from the observed weighted_horizontal_error_m
    # spread (a rough but reasonable substitute).
    if all(c in df.columns for c in ["b2b_std_x", "b2b_std_y", "b2b_std_z",
                                      "l5_std_x",  "l5_std_y",  "l5_std_z"]):
        var_b2b = (df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2) / 3.0
        var_l5  = (df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)  / 3.0
        var_combined = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6))
        r_var = var_combined.to_numpy()
        print("  Measurement noise: derived from per-epoch B2B/L5 std_x/y/z (preferred path).")
    else:
        fallback_var = (df["weighted_horizontal_error_m"].std()) ** 2
        r_var = np.full(len(df), max(fallback_var, 0.01))
        print("  Measurement noise: FALLBACK constant (std_x/y/z not found in this CSV).")

    f_east, f_north, f_up = kalman_filter_track(east, north, up, r_var, dt_arr)

    f_lat, f_lon, f_height = local_enu_to_latlon(
        f_east, f_north, f_up, ref_lat, ref_lon, ref_height
    )
    df["kalman_lat"]    = f_lat
    df["kalman_lon"]    = f_lon
    df["kalman_height"] = f_height

    df["kalman_horizontal_error_m"] = df.apply(
        lambda r: horizontal_distance_m(
            r.kalman_lat, r.kalman_lon, r.truth_lat, r.truth_lon
        ), axis=1
    )
    df["kalman_vertical_error_m"] = (df["kalman_height"] - df["truth_height"]).abs()

    df.to_csv(output_csv, index=False)

    kh = df["kalman_horizontal_error_m"]
    kv = df["kalman_vertical_error_m"]
    bh = df["weighted_horizontal_error_m"]
    bv = df["weighted_vertical_error_m"]

    print(f"\n  Stage 1 baseline -- horiz mean: {bh.mean():.3f}  vert mean: {bv.mean():.3f}")
    print(f"  Kalman-refined   -- horiz mean: {kh.mean():.3f}  vert mean: {kv.mean():.3f}")
    print(f"  Horizontal change: {100*(1 - kh.mean()/bh.mean()):+.1f}%   "
          f"Vertical change: {100*(1 - kv.mean()/bv.mean()):+.1f}%")
    print(f"  -> {output_csv}")

    return df


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python kalman_refine.py <baseline_error_csv> <output_csv>")
        sys.exit(1)
    refine_round(sys.argv[1], sys.argv[2])
