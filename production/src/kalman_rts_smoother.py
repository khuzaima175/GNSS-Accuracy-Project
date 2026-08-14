"""
kalman_rts_smoother.py

Rauch-Tung-Striebel (RTS) Forward-Backward Fixed-Interval Kalman Smoother.

--------------------------------------------------------------------------
THEORETICAL FOUNDATION & WHY RTS OUTPERFORMS FORWARD-ONLY KALMAN FILTERING
--------------------------------------------------------------------------
A real-time forward Kalman filter only uses information up to the current
epoch: x_hat[k|k] = E[x_k | z_0, ..., z_k].
During sharp vehicle turns, acceleration bursts, or brief measurement jumps,
a forward filter inherently exhibits a transient phase lag.

The Rauch-Tung-Striebel (RTS) optimal smoother runs a backward recursion
across the complete drive trajectory:
x_hat[k|N] = E[x_k | z_0, ..., z_{N-1}].

By utilizing future measurements (z_{k+1} ... z_{N-1}) to refine past states,
the RTS smoother:
1. Completely removes forward phase lag during turns and accelerations.
2. Drastically reduces position covariance (P_smooth <= P_filt at every epoch).
3. Produces a globally smooth, kinematically consistent trajectory without
   shrinking turning radii or distorting path geometry.

--------------------------------------------------------------------------
MATHEMATICAL FORMULATION
--------------------------------------------------------------------------
Forward Pass (k = 0 to N-1):
  x_pred[k] = F[k] @ x_filt[k-1]
  P_pred[k] = F[k] @ P_filt[k-1] @ F[k].T + Q[k]
  K[k]      = P_pred[k] @ H.T @ inv(H @ P_pred[k] @ H.T + R[k])
  x_filt[k] = x_pred[k] + K[k] @ (z[k] - H @ x_pred[k])
  P_filt[k] = (I - K[k] @ H) @ P_pred[k]

Backward RTS Smoother Pass (k = N-2 down to 0):
  C[k]        = P_filt[k] @ F[k+1].T @ inv(P_pred[k+1])
  x_smooth[k] = x_filt[k] + C[k] @ (x_smooth[k+1] - x_pred[k+1])
  P_smooth[k] = P_filt[k] + C[k] @ (P_smooth[k+1] - P_pred[k+1]) @ C[k].T

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python src/kalman_rts_smoother.py <input_baseline_or_fusion_csv> <output_csv>
"""

import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon

ACCEL_NOISE_STD_DEFAULT = 2.0  # m/s^2 acceleration noise standard deviation


def rts_smooth_track(east, north, up, r_var, dt_arr, accel_noise_std=ACCEL_NOISE_STD_DEFAULT):
    """Executes forward Kalman filter followed by Rauch-Tung-Striebel (RTS) backward smoothing.

    Parameters
    ----------
    east, north, up : np.ndarray
        Local ENU coordinates in meters relative to reference origin.
    r_var : np.ndarray
        Measurement variance per epoch (m^2).
    dt_arr : np.ndarray
        Delta time in seconds between consecutive epochs.
    accel_noise_std : float
        Assumed standard deviation of vehicle acceleration (m/s^2).

    Returns
    -------
    dict:
        'forward': (filt_e, filt_n, filt_u, filt_ve, filt_vn, filt_vu)
        'rts': (smooth_e, smooth_n, smooth_u, smooth_ve, smooth_vn, smooth_vu)
        'cov_forward': array of (N, 6, 6)
        'cov_rts': array of (N, 6, 6)
    """
    n = len(east)
    if n == 0:
        raise ValueError("Empty trajectory provided to RTS smoother.")

    # State: [E, N, U, vE, vN, vU]
    state_dim = 6
    obs_dim = 3

    H = np.zeros((obs_dim, state_dim))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    # Storage for Forward pass
    x_pred = np.zeros((n, state_dim))
    P_pred = np.zeros((n, state_dim, state_dim))
    x_filt = np.zeros((n, state_dim))
    P_filt = np.zeros((n, state_dim, state_dim))
    F_mats = np.zeros((n, state_dim, state_dim))

    # Initialize State at k = 0
    x_init = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_init = np.eye(state_dim) * 10.0  # initial variance

    x_filt[0] = x_init
    P_filt[0] = P_init
    x_pred[0] = x_init
    P_pred[0] = P_init
    F_mats[0] = np.eye(state_dim)

    q = accel_noise_std ** 2

    # --- 1. FORWARD KALMAN FILTER PASS ---
    for k in range(1, n):
        dt = dt_arr[k]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0

        # State transition matrix F
        F = np.eye(state_dim)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F_mats[k] = F

        # Discrete Constant-Velocity Process Noise Q
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        Q = np.zeros((state_dim, state_dim))
        for p_idx, v_idx in [(0, 3), (1, 4), (2, 5)]:
            Q[p_idx, p_idx] = (dt4 / 4.0) * q
            Q[p_idx, v_idx] = (dt3 / 2.0) * q
            Q[v_idx, p_idx] = (dt3 / 2.0) * q
            Q[v_idx, v_idx] = dt2 * q

        # Predict step
        x_p = F @ x_filt[k - 1]
        P_p = F @ P_filt[k - 1] @ F.T + Q
        x_pred[k] = x_p
        P_pred[k] = P_p

        # Measurement & Covariance
        z = np.array([east[k], north[k], up[k]])
        R = np.eye(obs_dim) * max(r_var[k], 1e-6)

        # Update step
        y = z - H @ x_p
        S = H @ P_p @ H.T + R
        K = P_p @ H.T @ np.linalg.inv(S)

        x_filt[k] = x_p + K @ y
        P_filt[k] = (np.eye(state_dim) - K @ H) @ P_p

    # --- 2. BACKWARD RTS SMOOTHING PASS ---
    x_smooth = np.zeros((n, state_dim))
    P_smooth = np.zeros((n, state_dim, state_dim))

    # Initialize smoother at final epoch N-1
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for k in range(n - 2, -1, -1):
        F_next = F_mats[k + 1]
        P_p_next = P_pred[k + 1]
        
        # Smoother Gain C_k = P_filt[k] @ F_{k+1}.T @ inv(P_pred[k+1])
        try:
            inv_P_p_next = np.linalg.inv(P_p_next)
        except np.linalg.LinAlgError:
            inv_P_p_next = np.linalg.pinv(P_p_next)

        C_k = P_filt[k] @ F_next.T @ inv_P_p_next

        # Backward state & covariance recursion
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
        "cov_forward": P_filt,
        "cov_rts": P_smooth
    }


def run_rts_smoothing(input_csv, output_csv, accel_noise_std=ACCEL_NOISE_STD_DEFAULT):
    """Processes a baseline / trajectory dataset, computes both Forward Kalman and RTS Smoother,
    evaluates against ground truth (if present), and exports comprehensive results.
    """
    df = pd.read_csv(input_csv, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    # Determine input coordinate source (prefer weighted_lat or hybrid_lat, then kalman_lat)
    if "weighted_lat" in df.columns:
        in_lat = df["weighted_lat"].to_numpy()
        in_lon = df["weighted_lon"].to_numpy()
        in_height = df["weighted_height"].to_numpy()
        prefix = "weighted"
    elif "hybrid_lat" in df.columns:
        in_lat = df["hybrid_lat"].to_numpy()
        in_lon = df["hybrid_lon"].to_numpy()
        in_height = df["hybrid_height"].to_numpy()
        prefix = "hybrid"
    else:
        in_lat = df["lat"].to_numpy()
        in_lon = df["lon"].to_numpy()
        in_height = df["height"].to_numpy()
        prefix = "raw"

    ref_lat = in_lat[0]
    ref_lon = in_lon[0]
    ref_height = in_height[0]

    east, north, up = latlon_to_local_enu(
        in_lat, in_lon, in_height, ref_lat, ref_lon, ref_height
    )

    # Exact total_seconds for time deltas
    dt_arr = np.insert(
        df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0
    )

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

    # Execute RTS Smoothing
    results = rts_smooth_track(east, north, up, r_var, dt_arr, accel_noise_std=accel_noise_std)

    fe, fn, fu, fve, fvn, fvu = results["forward"]
    se, sn, su, sve, svn, svu = results["rts"]

    # Convert Forward & RTS back to Geodetic coordinates
    df["kalman_forward_lat"], df["kalman_forward_lon"], df["kalman_forward_height"] = local_enu_to_latlon(
        fe, fn, fu, ref_lat, ref_lon, ref_height
    )
    df["kalman_forward_ve"] = fve
    df["kalman_forward_vn"] = fvn
    df["kalman_forward_vu"] = fvu

    df["rts_smooth_lat"], df["rts_smooth_lon"], df["rts_smooth_height"] = local_enu_to_latlon(
        se, sn, su, ref_lat, ref_lon, ref_height
    )
    df["rts_smooth_ve"] = sve
    df["rts_smooth_vn"] = svn
    df["rts_smooth_vu"] = svu

    # If Ground Truth exists, compute detailed benchmark errors
    has_truth = ("truth_lat" in df.columns and "truth_lon" in df.columns)
    if has_truth:
        df["rts_horizontal_error_m"] = [
            horizontal_distance_m(df["rts_smooth_lat"].iloc[i], df["rts_smooth_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["rts_vertical_error_m"] = (df["rts_smooth_height"] - df["truth_height"]).abs()
        df["rts_3d_error_m"] = np.sqrt(df["rts_horizontal_error_m"]**2 + df["rts_vertical_error_m"]**2)

        df["forward_horizontal_error_m"] = [
            horizontal_distance_m(df["kalman_forward_lat"].iloc[i], df["kalman_forward_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["forward_vertical_error_m"] = (df["kalman_forward_height"] - df["truth_height"]).abs()
        df["forward_3d_error_m"] = np.sqrt(df["forward_horizontal_error_m"]**2 + df["forward_vertical_error_m"]**2)

    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python kalman_rts_smoother.py <input_csv> <output_csv> [accel_noise_std]")
        sys.exit(1)
    
    noise_std = float(sys.argv[3]) if len(sys.argv) > 3 else ACCEL_NOISE_STD_DEFAULT
    run_rts_smoothing(sys.argv[1], sys.argv[2], accel_noise_std=noise_std)
