"""
kalman_raim_gated.py

Implements Chi-Square (χ²) Normalized Innovation Squared (NIS) Gating,
Fault Detection & Exclusion (FDE), and Receiver Autonomous Integrity Monitoring (RAIM)
integrated with Constant-Velocity Kalman Filtering and RTS Smoothing.

--------------------------------------------------------------------------
THEORETICAL FOUNDATION
--------------------------------------------------------------------------
During urban driving, tree canopies, bridge underpasses, and multipath reflections,
individual GNSS streams experience sudden multi-meter position jumps (anomalies).
If fed directly into a Kalman filter, these anomalies contaminate velocity estimates
and cause trajectory overshoot.

This module computes the Normalized Innovation Squared (NIS / Mahalanobis distance):
    gamma_k = y_k.T @ inv(S_k) @ y_k
where:
    y_k = z_k - H @ x_pred[k]       (Measurement innovation / residual)
    S_k = H @ P_pred[k] @ H.T + R_k (Innovation covariance)

Under Gaussian noise conditions with d = 3 degrees of freedom (East, North, Up):
    gamma_k ~ Chi-Square(3)

Statistical Thresholds (d = 3):
    - χ²(3, 0.95)  = 7.815   (Nominal 95% Confidence Bound)
    - χ²(3, 0.99)  = 11.345  (99% Outlier Gate)
    - χ²(3, 0.999) = 16.266  (99.9% Severe Anomaly / Hard Fault Exclusion)

--------------------------------------------------------------------------
TWO-TIER ANOMALY MITIGATION (RAIM / FDE)
--------------------------------------------------------------------------
1. NOMINAL (gamma_k <= 7.815):
   Standard Kalman update with nominal measurement covariance R_k.

2. SOFT GATING (7.815 < gamma_k <= 16.266):
   Adaptive covariance inflation: R_k_eff = (gamma_k / 7.815) * R_k.
   Dampens the Kalman gain K_k, preventing transient multipath jumps from
   corrupting the velocity state while preserving continuous trajectory tracking.

3. HARD EXCLUSION / FAULT REJECTION (gamma_k > 16.266):
   Measurement z_k is flagged as FAULT / REJECTED.
   Measurement update is skipped entirely: x_filt[k] = x_pred[k], P_filt[k] = P_pred[k].
   Trajectory bridges the glitch seamlessly using kinematic dead reckoning.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python src/kalman_raim_gated.py <input_csv> <output_csv>
"""

import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon

ACCEL_NOISE_STD_DEFAULT = 2.0  # m/s^2

# Chi-Square Critical Values for d = 3 degrees of freedom
CHI2_3_95  = 7.815   # 95% confidence
CHI2_3_99  = 11.345  # 99% confidence
CHI2_3_999 = 16.266  # 99.9% confidence (hard exclusion threshold)


def raim_gated_kalman_track(east, north, up, r_var, dt_arr,
                            accel_noise_std=ACCEL_NOISE_STD_DEFAULT,
                            chi2_soft_thresh=CHI2_3_95,
                            chi2_hard_thresh=CHI2_3_999):
    """Executes Chi-Square RAIM/FDE Gated Kalman Filter followed by RTS Backward Smoothing.

    Returns
    -------
    dict containing filtered states, RTS smoothed states, NIS statistics, and fault flags.
    """
    n = len(east)
    if n == 0:
        raise ValueError("Empty trajectory provided.")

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

    nis_history = np.zeros(n)
    gate_status = np.zeros(n, dtype=int)  # 0 = Nominal, 1 = Soft Downweighted, 2 = Hard Excluded
    r_inflation_factors = np.ones(n)

    # Initial State at k = 0
    x_init = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_init = np.eye(state_dim) * 10.0

    x_filt[0] = x_init
    P_filt[0] = P_init
    x_pred[0] = x_init
    P_pred[0] = P_init
    F_mats[0] = np.eye(state_dim)

    q = accel_noise_std ** 2

    # --- 1. FORWARD PASS WITH RAIM / FDE CHI-SQUARE GATING ---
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

        # Predict
        x_p = F @ x_filt[k - 1]
        P_p = F @ P_filt[k - 1] @ F.T + Q
        x_pred[k] = x_p
        P_pred[k] = P_p

        # Measurement
        z = np.array([east[k], north[k], up[k]])
        R_base = np.eye(obs_dim) * max(r_var[k], 1e-6)

        # Innovation (Residual)
        y = z - H @ x_p
        S = H @ P_p @ H.T + R_base

        try:
            inv_S = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            inv_S = np.linalg.pinv(S)

        # Normalized Innovation Squared (NIS / Mahalanobis Metric)
        gamma_k = float(y.T @ inv_S @ y)
        nis_history[k] = gamma_k

        # --- GATING / FDE LOGIC ---
        if gamma_k > chi2_hard_thresh:
            # CASE 3: HARD FAULT EXCLUSION (Glitch / Severe Multipath Outlier)
            gate_status[k] = 2  # Hard rejected
            r_inflation_factors[k] = np.nan
            # Pure kinematic dead reckoning propagation
            x_filt[k] = x_p
            P_filt[k] = P_p

        elif gamma_k > chi2_soft_thresh:
            # CASE 2: SOFT GATING (Adaptive Covariance Inflation)
            gate_status[k] = 1  # Soft downweighted
            scale = gamma_k / chi2_soft_thresh
            r_inflation_factors[k] = scale
            R_eff = R_base * scale

            S_eff = H @ P_p @ H.T + R_eff
            try:
                inv_S_eff = np.linalg.inv(S_eff)
            except np.linalg.LinAlgError:
                inv_S_eff = np.linalg.pinv(S_eff)

            K = P_p @ H.T @ inv_S_eff
            x_filt[k] = x_p + K @ y
            P_filt[k] = (np.eye(state_dim) - K @ H) @ P_p

        else:
            # CASE 1: NOMINAL GAUSSIAN INNOVATION
            gate_status[k] = 0  # Nominal
            r_inflation_factors[k] = 1.0
            K = P_p @ H.T @ inv_S
            x_filt[k] = x_p + K @ y
            P_filt[k] = (np.eye(state_dim) - K @ H) @ P_p

    # --- 2. BACKWARD RTS SMOOTHER WITH GATED COVARIANCES ---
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
        "nis": nis_history,
        "gate_status": gate_status,
        "r_inflation": r_inflation_factors,
        "cov_forward": P_filt,
        "cov_rts": P_smooth
    }


def run_raim_gated_smoothing(input_csv, output_csv, accel_noise_std=ACCEL_NOISE_STD_DEFAULT):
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

    res = raim_gated_kalman_track(east, north, up, r_var, dt_arr, accel_noise_std=accel_noise_std)

    fe, fn, fu, fve, fvn, fvu = res["forward"]
    se, sn, su, sve, svn, svu = res["rts"]

    df["raim_forward_lat"], df["raim_forward_lon"], df["raim_forward_height"] = local_enu_to_latlon(fe, fn, fu, ref_lat, ref_lon, ref_height)
    df["raim_rts_lat"], df["raim_rts_lon"], df["raim_rts_height"] = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_height)

    df["raim_nis"] = res["nis"]
    df["raim_gate_status"] = res["gate_status"]  # 0=Nominal, 1=Soft, 2=Hard Reject
    df["raim_r_inflation"] = res["r_inflation"]

    has_truth = ("truth_lat" in df.columns and "truth_lon" in df.columns)
    if has_truth:
        df["raim_rts_horizontal_error_m"] = [
            horizontal_distance_m(df["raim_rts_lat"].iloc[i], df["raim_rts_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["raim_rts_vertical_error_m"] = (df["raim_rts_height"] - df["truth_height"]).abs()
        df["raim_rts_3d_error_m"] = np.sqrt(df["raim_rts_horizontal_error_m"]**2 + df["raim_rts_vertical_error_m"]**2)

        df["raim_forward_horizontal_error_m"] = [
            horizontal_distance_m(df["raim_forward_lat"].iloc[i], df["raim_forward_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["raim_forward_vertical_error_m"] = (df["raim_forward_height"] - df["truth_height"]).abs()
        df["raim_forward_3d_error_m"] = np.sqrt(df["raim_forward_horizontal_error_m"]**2 + df["raim_forward_vertical_error_m"]**2)

    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python kalman_raim_gated.py <input_csv> <output_csv> [accel_noise_std]")
        sys.exit(1)
    run_raim_gated_smoothing(sys.argv[1], sys.argv[2],
                             accel_noise_std=float(sys.argv[3]) if len(sys.argv) > 3 else ACCEL_NOISE_STD_DEFAULT)
