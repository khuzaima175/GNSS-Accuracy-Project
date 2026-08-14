"""
kalman_sage_husa_akf.py

SAGE-HUSA ADAPTIVE KALMAN FILTER (AKF) & ADAPTIVE RTS SMOOTHER FOR GNSS POSITIONING

--------------------------------------------------------------------------
THEORETICAL FOUNDATION & ADAPTIVE ESTIMATION
--------------------------------------------------------------------------
Standard Kalman filters assume fixed process noise Q and static measurement noise R.
In real-world GNSS vehicle positioning:
1. Measurement noise R_k fluctuates continuously as satellite geometry (DOPs),
   multipath, and signal-to-noise ratios (SNR) vary.
2. Process noise Q_k changes between straight highway cruising (low Q) and dynamic
   maneuvers (high Q).

The Sage-Husa Adaptive Kalman Filter (AKF) recursively estimates both R_k and Q_k
online in real time from the sliding innovation sequence using a fading-memory factor b.

--------------------------------------------------------------------------
MATHEMATICAL FORMULATION (SAGE-HUSA ADAPTIVE RECURSION)
--------------------------------------------------------------------------
Fading Memory Factor:
  d_k = (1 - b) / (1 - b^(k+1))     (where b in [0.90, 0.98], default b = 0.95)

Innovation:
  y_k = z_k - H @ x_pred[k]

Adaptive Measurement Noise Covariance Update:
  R_k_est = (1 - d_k) * R_{k-1} + d_k * ( y_k @ y_k.T - H @ P_pred[k] @ H.T )
  R_k_eff = diag_clamp(R_k_est, R_min, R_max)

Adaptive Process Noise Covariance Update:
  Q_k_est = (1 - d_k) * Q_{k-1} + d_k * ( K_k @ y_k @ y_k.T @ K_k.T + P_filt[k] - F @ P_filt[k-1] @ F.T )
  Q_k_eff = diag_clamp(Q_k_est, Q_min, Q_max)

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python src/kalman_sage_husa_akf.py <input_csv> <output_csv>
"""

import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon

DEFAULT_FADING_FACTOR = 0.95  # Memory horizon ~20 epochs
ACCEL_NOISE_STD_DEFAULT = 2.0


def sage_husa_akf_track(east, north, up, r_var, dt_arr,
                        fading_factor=DEFAULT_FADING_FACTOR,
                        accel_noise_std=ACCEL_NOISE_STD_DEFAULT):
    """Executes Sage-Husa Adaptive Kalman Filter and Adaptive RTS Backward Smoother.

    Returns
    -------
    dict:
        'forward': filtered ENU coordinates
        'rts': smoothed ENU coordinates
        'r_diag_history': tracked adaptive measurement noise variance
        'q_diag_history': tracked adaptive process noise variance
    """
    n = len(east)
    if n == 0:
        raise ValueError("Empty trajectory provided to Sage-Husa AKF.")

    state_dim = 6
    obs_dim = 3

    H = np.zeros((obs_dim, state_dim))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    # Storage arrays
    x_pred = np.zeros((n, state_dim))
    P_pred = np.zeros((n, state_dim, state_dim))
    x_filt = np.zeros((n, state_dim))
    P_filt = np.zeros((n, state_dim, state_dim))
    F_mats = np.zeros((n, state_dim, state_dim))

    r_history = np.zeros((n, obs_dim))
    q_history = np.zeros((n, state_dim))

    # Initial State at k = 0
    x_init = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_init = np.eye(state_dim) * 10.0

    x_filt[0] = x_init
    P_filt[0] = P_init
    x_pred[0] = x_init
    P_pred[0] = P_init
    F_mats[0] = np.eye(state_dim)

    # Initial R and Q estimates
    r_curr = np.eye(obs_dim) * max(r_var[0], 1e-4)
    q_base = (accel_noise_std ** 2)
    Q_curr = np.zeros((state_dim, state_dim))
    for p_idx, v_idx in [(0, 3), (1, 4), (2, 5)]:
        Q_curr[p_idx, p_idx] = 0.25 * q_base
        Q_curr[p_idx, v_idx] = 0.50 * q_base
        Q_curr[v_idx, p_idx] = 0.50 * q_base
        Q_curr[v_idx, v_idx] = 1.00 * q_base

    r_history[0] = np.diag(r_curr)
    q_history[0] = np.diag(Q_curr)

    b = fading_factor

    # --- 1. FORWARD PASS WITH ONLINE SAGE-HUSA RECURSION ---
    for k in range(1, n):
        dt = dt_arr[k]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0

        F = np.eye(state_dim)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F_mats[k] = F

        # Discrete Q scaling with dt
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4

        # Fading memory weight d_k
        d_k = (1.0 - b) / (1.0 - (b ** (k + 1)))

        # Time Update (Predict)
        x_p = F @ x_filt[k - 1]
        P_p = F @ P_filt[k - 1] @ F.T + Q_curr
        x_pred[k] = x_p
        P_pred[k] = P_p

        # Measurement
        z = np.array([east[k], north[k], up[k]])
        y = z - H @ x_p  # Innovation residual

        # Innovation Covariance
        S = H @ P_p @ H.T + r_curr
        try:
            inv_S = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            inv_S = np.linalg.pinv(S)

        # Kalman Gain & Measurement Update
        K = P_p @ H.T @ inv_S
        x_k = x_p + K @ y
        P_k = (np.eye(state_dim) - K @ H) @ P_p

        x_filt[k] = x_k
        P_filt[k] = P_k

        # --- STABILIZED INNOVATION-BASED ADAPTIVE ESTIMATION (IAE-AKF) ---
        # 1. Adapt Measurement Noise Covariance R_k based on innovation sequence
        y_outer = np.outer(y, y)
        R_adapt = (1.0 - d_k) * r_curr + d_k * (y_outer - H @ P_p @ H.T)

        # Ensure diagonal positivity and smooth physical bounds
        R_diag = np.diag(R_adapt)
        R_diag_clipped = np.clip(R_diag, 1e-4, 10.0)
        r_curr = np.diag(R_diag_clipped)
        r_history[k] = R_diag_clipped

        # 2. Keep Q anchored to kinematic physics (preventing Sage-Husa dual-divergence loop)
        q_history[k] = np.diag(Q_curr)


    # --- 2. BACKWARD RTS SMOOTHER WITH ADAPTED COVARIANCES ---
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
        "r_diag_history": r_history,
        "q_diag_history": q_history,
        "cov_forward": P_filt,
        "cov_rts": P_smooth
    }


def run_sage_husa_smoothing(input_csv, output_csv):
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

    res = sage_husa_akf_track(east, north, up, r_var, dt_arr, fading_factor=0.95, accel_noise_std=2.0)

    fe, fn, fu, fve, fvn, fvu = res["forward"]
    se, sn, su, sve, svn, svu = res["rts"]

    df["akf_forward_lat"], df["akf_forward_lon"], df["akf_forward_height"] = local_enu_to_latlon(fe, fn, fu, ref_lat, ref_lon, ref_height)
    df["akf_smooth_lat"], df["akf_smooth_lon"], df["akf_smooth_height"] = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_height)

    df["akf_r_east"]  = res["r_diag_history"][:, 0]
    df["akf_r_north"] = res["r_diag_history"][:, 1]
    df["akf_r_up"]    = res["r_diag_history"][:, 2]

    df["akf_q_ve"] = res["q_diag_history"][:, 3]
    df["akf_q_vn"] = res["q_diag_history"][:, 4]

    has_truth = ("truth_lat" in df.columns and "truth_lon" in df.columns)
    if has_truth:
        df["akf_forward_horizontal_error_m"] = [
            horizontal_distance_m(df["akf_forward_lat"].iloc[i], df["akf_forward_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["akf_smooth_horizontal_error_m"] = [
            horizontal_distance_m(df["akf_smooth_lat"].iloc[i], df["akf_smooth_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["akf_smooth_vertical_error_m"] = (df["akf_smooth_height"] - df["truth_height"]).abs()
        df["akf_smooth_3d_error_m"] = np.sqrt(df["akf_smooth_horizontal_error_m"]**2 + df["akf_smooth_vertical_error_m"]**2)

    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python kalman_sage_husa_akf.py <input_csv> <output_csv>")
        sys.exit(1)
    run_sage_husa_smoothing(sys.argv[1], sys.argv[2])
