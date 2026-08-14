"""
kalman_nhc_zupt_filter.py

VEHICLE NON-HOLONOMIC CONSTRAINTS (NHC) & ZERO VELOCITY UPDATES (ZUPT)
INTEGRATED WITH STATE ESTIMATION AND RTS SMOOTHING

--------------------------------------------------------------------------
THEORETICAL FOUNDATION & VEHICULAR KINEMATIC GEOMETRY
--------------------------------------------------------------------------
Ground vehicles (automobiles, vans, trucks) are non-holonomic systems subject to
physical kinematic non-slip constraints:
1. Under normal driving, a vehicle cannot slide laterally sideways (v_lateral = 0).
2. A vehicle remains on the road surface without jumping/flying (v_vertical = 0).
3. When stationary (stopped at intersections / signals), all velocity components = 0.

Standard GNSS filters only observe position [E, N, U], allowing unconstrained velocity
jitter and lateral trajectory drift.

This module introduces two physical pseudo-measurement updates:

1. NON-HOLONOMIC CONSTRAINTS (NHC) (Active when vehicle is moving, speed >= 0.5 m/s):
   In the vehicle body frame:
     v_lateral  =  v_E * cos(heading) - v_N * sin(heading) = 0 + nu_lat
     v_vertical =  v_U                                     = 0 + nu_vert
   Pseudo-measurement z_NHC = [0, 0]^T
   Observation Matrix H_NHC = [ [0, 0, 0,  cos(theta), -sin(theta), 0],
                                [0, 0, 0,      0,           0,     1] ]

2. ZERO VELOCITY UPDATES (ZUPT) (Active when vehicle is stationary, speed < 0.5 m/s):
   Pseudo-measurement z_ZUPT = [0, 0, 0]^T
   Observation Matrix H_ZUPT = [ [0, 0, 0, 1, 0, 0],
                                 [0, 0, 0, 0, 1, 0],
                                 [0, 0, 0, 0, 0, 1] ]
   Completely locks stationary position drift and eliminates idle wander.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python src/kalman_nhc_zupt_filter.py <input_csv> <output_csv>
"""

import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from gnss_utils import horizontal_distance_m, bearing_deg, latlon_to_local_enu, local_enu_to_latlon

ACCEL_NOISE_STD_DEFAULT = 2.0  # m/s^2

# NHC & ZUPT Uncertainty Parameters
SIGMA_NHC_LAT  = 0.15   # m/s lateral velocity pseudo-measurement noise
SIGMA_NHC_VERT = 0.08   # m/s vertical velocity pseudo-measurement noise
SIGMA_ZUPT     = 0.01   # m/s zero-velocity measurement noise (tight lock)
STOPPED_SPEED_THRESH = 0.5  # m/s threshold below which ZUPT is activated


def nhc_zupt_kalman_track(east, north, up, r_var, dt_arr, headings_deg=None,
                          accel_noise_std=ACCEL_NOISE_STD_DEFAULT):
    """Executes Kinematically Constrained (NHC + ZUPT) Kalman Filter & RTS Smoother.

    Returns
    -------
    dict containing forward constrained trajectory, RTS smoothed trajectory,
    and ZUPT/NHC activation flags.
    """
    n = len(east)
    if n == 0:
        raise ValueError("Empty trajectory provided.")

    state_dim = 6
    obs_dim_pos = 3

    # Primary GNSS Position Observation Matrix
    H_pos = np.zeros((obs_dim_pos, state_dim))
    H_pos[0, 0] = H_pos[1, 1] = H_pos[2, 2] = 1.0

    # Storage arrays
    x_pred = np.zeros((n, state_dim))
    P_pred = np.zeros((n, state_dim, state_dim))
    x_filt = np.zeros((n, state_dim))
    P_filt = np.zeros((n, state_dim, state_dim))
    F_mats = np.zeros((n, state_dim, state_dim))

    zupt_flags = np.zeros(n, dtype=bool)
    nhc_flags  = np.zeros(n, dtype=bool)

    # Initial State at k = 0
    x_init = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_init = np.eye(state_dim) * 10.0

    x_filt[0] = x_init
    P_filt[0] = P_init
    x_pred[0] = x_init
    P_pred[0] = P_init
    F_mats[0] = np.eye(state_dim)

    q = accel_noise_std ** 2

    # Estimate heading if not provided
    if headings_deg is None or len(headings_deg) != n or np.all(np.isnan(headings_deg)):
        headings_deg = np.zeros(n)
        for i in range(1, n):
            de = east[i] - east[i - 1]
            dn = north[i] - north[i - 1]
            if np.hypot(de, dn) > 0.1:
                headings_deg[i] = (np.degrees(np.arctan2(de, dn)) + 360) % 360
            else:
                headings_deg[i] = headings_deg[i - 1]
        headings_deg[0] = headings_deg[1] if n > 1 else 0.0

    # --- 1. FORWARD PASS WITH NHC & ZUPT CONSTRAINTS ---
    for k in range(1, n):
        dt = dt_arr[k]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0

        F = np.eye(state_dim)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F_mats[k] = F

        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        Q = np.zeros((state_dim, state_dim))
        for p_idx, v_idx in [(0, 3), (1, 4), (2, 5)]:
            Q[p_idx, p_idx] = (dt4 / 4.0) * q
            Q[p_idx, v_idx] = (dt3 / 2.0) * q
            Q[v_idx, p_idx] = (dt3 / 2.0) * q
            Q[v_idx, v_idx] = dt2 * q

        # Step 1: Kinematic Time Propagation (Predict)
        x_p = F @ x_filt[k - 1]
        P_p = F @ P_filt[k - 1] @ F.T + Q
        x_pred[k] = x_p
        P_pred[k] = P_p

        # Step 2: Primary GNSS Position Update
        z_pos = np.array([east[k], north[k], up[k]])
        R_pos = np.eye(obs_dim_pos) * max(r_var[k], 1e-6)

        y_pos = z_pos - H_pos @ x_p
        S_pos = H_pos @ P_p @ H_pos.T + R_pos
        try:
            K_pos = P_p @ H_pos.T @ np.linalg.inv(S_pos)
        except np.linalg.LinAlgError:
            K_pos = P_p @ H_pos.T @ np.linalg.pinv(S_pos)

        x_curr = x_p + K_pos @ y_pos
        P_curr = (np.eye(state_dim) - K_pos @ H_pos) @ P_p

        # Step 3: Check Vehicle Speed & Apply Physical Constraints
        v_est_mag = np.hypot(x_curr[3], x_curr[4])

        if v_est_mag < STOPPED_SPEED_THRESH:
            # === VEHICLE IS STATIONARY: APPLY ZERO VELOCITY UPDATE (ZUPT) ===
            zupt_flags[k] = True
            H_zupt = np.zeros((3, state_dim))
            H_zupt[0, 3] = H_zupt[1, 4] = H_zupt[2, 5] = 1.0

            z_zupt = np.array([0.0, 0.0, 0.0])
            R_zupt = np.eye(3) * (SIGMA_ZUPT ** 2)

            y_zupt = z_zupt - H_zupt @ x_curr
            S_zupt = H_zupt @ P_curr @ H_zupt.T + R_zupt
            try:
                K_zupt = P_curr @ H_zupt.T @ np.linalg.inv(S_zupt)
            except np.linalg.LinAlgError:
                K_zupt = P_curr @ H_zupt.T @ np.linalg.pinv(S_zupt)

            x_curr = x_curr + K_zupt @ y_zupt
            P_curr = (np.eye(state_dim) - K_zupt @ H_zupt) @ P_curr

        else:
            # === VEHICLE IS MOVING: APPLY NON-HOLONOMIC CONSTRAINTS (NHC) ===
            nhc_flags[k] = True
            # Use provided heading or updated velocity heading
            heading_rad = np.radians(headings_deg[k]) if np.isfinite(headings_deg[k]) else np.arctan2(x_curr[3], x_curr[4])
            cos_th = np.cos(heading_rad)
            sin_th = np.sin(heading_rad)

            # Lateral velocity & Vertical velocity = 0
            H_nhc = np.zeros((2, state_dim))
            H_nhc[0, 3] = cos_th    # v_lateral = v_E * cos(th) - v_N * sin(th)
            H_nhc[0, 4] = -sin_th
            H_nhc[1, 5] = 1.0       # v_vertical = v_U

            z_nhc = np.array([0.0, 0.0])
            R_nhc = np.diag([SIGMA_NHC_LAT ** 2, SIGMA_NHC_VERT ** 2])

            y_nhc = z_nhc - H_nhc @ x_curr
            S_nhc = H_nhc @ P_curr @ H_nhc.T + R_nhc
            try:
                K_nhc = P_curr @ H_nhc.T @ np.linalg.inv(S_nhc)
            except np.linalg.LinAlgError:
                K_nhc = P_curr @ H_nhc.T @ np.linalg.pinv(S_nhc)

            x_curr = x_curr + K_nhc @ y_nhc
            P_curr = (np.eye(state_dim) - K_nhc @ H_nhc) @ P_curr

        x_filt[k] = x_curr
        P_filt[k] = P_curr

    # --- 2. BACKWARD RTS SMOOTHER OVER CONSTRAINED STATES ---
    x_smooth = np.zeros((n, state_dim))
    P_smooth = np.zeros((n, state_dim, state_dim))

    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for k in range(n - 2, -1, -1):
        F_next = F_mats[k + 1]
        P_p_next = P_pred[k + 1]

        try:
            inv_P_p_next = np.linalg.inv(P_p_next)
        except np.linalg.LinAlgError:
            inv_P_p_next = np.linalg.pinv(P_p_next)

        C_k = P_filt[k] @ F_next.T @ inv_P_p_next
        x_smooth[k] = x_filt[k] + C_k @ (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = P_filt[k] + C_k @ (P_smooth[k + 1] - P_p_next) @ C_k.T

    return {
        "forward": (
            x_filt[:, 0], x_filt[:, 1], x_filt[:, 2],
            x_filt[:, 3], x_filt[:, 4], x_filt[:, 5]
        ),
        "rts": (
            x_smooth[:, 0], x_smooth[:, 1], x_smooth[:, 2],
            x_smooth[:, 3], x_smooth[:, 4], x_smooth[:, 5]
        ),
        "zupt_active": zupt_flags,
        "nhc_active": nhc_flags,
        "cov_forward": P_filt,
        "cov_rts": P_smooth
    }


def run_nhc_zupt_smoothing(input_csv, output_csv):
    df = pd.read_csv(input_csv, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    if "weighted_lat" in df.columns:
        in_lat, in_lon, in_height = df["weighted_lat"].to_numpy(), df["weighted_lon"].to_numpy(), df["weighted_height"].to_numpy()
        prefix = "weighted"
    elif "hybrid_lat" in df.columns:
        in_lat, in_lon, in_height = df["hybrid_lat"].to_numpy(), df["hybrid_lon"].to_numpy(), df["hybrid_height"].to_numpy()
        prefix = "hybrid"
    else:
        in_lat, in_lon, in_height = df["lat"].to_numpy(), df["lon"].to_numpy(), df["height"].to_numpy()
        prefix = "raw"

    ref_lat, ref_lon, ref_height = in_lat[0], in_lon[0], in_height[0]
    east, north, up = latlon_to_local_enu(in_lat, in_lon, in_height, ref_lat, ref_lon, ref_height)

    dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)

    # Extract headings if available
    headings = df["heading_deg"].to_numpy() if "heading_deg" in df.columns else None

    # Calculate measurement variance R
    if all(c in df.columns for c in ["b2b_std_x", "b2b_std_y", "b2b_std_z",
                                     "l5_std_x",  "l5_std_y",  "l5_std_z"]):
        var_b2b = (df["b2b_std_x"]**2 + df["b2b_std_y"]**2 + df["b2b_std_z"]**2) / 3.0
        var_l5  = (df["l5_std_x"]**2  + df["l5_std_y"]**2  + df["l5_std_z"]**2)  / 3.0
        var_combined = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6))
        r_var = var_combined.to_numpy()
    elif f"{prefix}_horizontal_error_m" in df.columns:
        fallback_var = (df[f"{prefix}_horizontal_error_m"].std()) ** 2
        r_var = np.full(len(df), max(fallback_var, 0.01))
    else:
        r_var = np.full(len(df), 1.0)

    res = nhc_zupt_kalman_track(east, north, up, r_var, dt_arr, headings_deg=headings, accel_noise_std=2.0)

    fe, fn, fu, fve, fvn, fvu = res["forward"]
    se, sn, su, sve, svn, svu = res["rts"]

    df["nhc_forward_lat"], df["nhc_forward_lon"], df["nhc_forward_height"] = local_enu_to_latlon(fe, fn, fu, ref_lat, ref_lon, ref_height)
    df["nhc_smooth_lat"], df["nhc_smooth_lon"], df["nhc_smooth_height"] = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_height)

    df["nhc_forward_ve"] = fve
    df["nhc_forward_vn"] = fvn
    df["nhc_forward_vu"] = fvu
    df["nhc_smooth_ve"]  = sve
    df["nhc_smooth_vn"]  = svn
    df["nhc_smooth_vu"]  = svu

    df["nhc_active_flag"]  = res["nhc_active"]
    df["zupt_active_flag"] = res["zupt_active"]

    has_truth = ("truth_lat" in df.columns and "truth_lon" in df.columns)
    if has_truth:
        df["nhc_forward_horizontal_error_m"] = [
            horizontal_distance_m(df["nhc_forward_lat"].iloc[i], df["nhc_forward_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["nhc_smooth_horizontal_error_m"] = [
            horizontal_distance_m(df["nhc_smooth_lat"].iloc[i], df["nhc_smooth_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["nhc_smooth_vertical_error_m"] = (df["nhc_smooth_height"] - df["truth_height"]).abs()
        df["nhc_smooth_3d_error_m"] = np.sqrt(df["nhc_smooth_horizontal_error_m"]**2 + df["nhc_smooth_vertical_error_m"]**2)

    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python kalman_nhc_zupt_filter.py <input_csv> <output_csv>")
        sys.exit(1)
    run_nhc_zupt_smoothing(sys.argv[1], sys.argv[2])
