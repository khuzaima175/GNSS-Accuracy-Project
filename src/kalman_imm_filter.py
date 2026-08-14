"""
kalman_imm_filter.py

INTERACTING MULTIPLE MODEL (IMM) KALMAN FILTER & IMM-SMOOTHER FOR VEHICULAR GNSS

--------------------------------------------------------------------------
THEORETICAL FOUNDATION & WHY IMM OUTPERFORMS SINGLE-MODEL KALMAN FILTERS
--------------------------------------------------------------------------
A standard single-model Kalman filter assumes one static motion model (e.g. Constant
Velocity with a fixed Q). In real-world driving:
- On straight roads: low process noise (Q_low) is optimal to filter out GNSS jitter.
- During sharp turns/braking: low process noise creates lag/overshoot, requiring high
  process noise (Q_high) to track rapid maneuvers.

The Interacting Multiple Model (IMM) filter runs M kinematic models in parallel:
  Model 1: Straight-Line Cruising (Low Dynamics, q1 = (0.4 m/s^2)^2)
  Model 2: Urban Maneuvering       (Medium Dynamics, q2 = (1.8 m/s^2)^2)
  Model 3: Aggressive Cornering    (High Dynamics Turn, q3 = (4.5 m/s^2)^2)

At every epoch, the IMM:
1. Mixes model states via Markov transition probabilities.
2. Updates each filter with the new GNSS measurement.
3. Computes Gaussian likelihoods Lambda_j(k) and updates model probabilities mu_j(k).
4. Fuses all models into a single optimal Bayesian state estimate.
5. Performs backward smoothing for global trajectory optimization.

--------------------------------------------------------------------------
MATHEMATICAL FORMULATION
--------------------------------------------------------------------------
Model Interaction:
  c_bar_j = sum_i( Pi_{ij} * mu_i(k-1) )
  mu_{i|j} = (Pi_{ij} * mu_i(k-1)) / c_bar_j
  x_0j(k-1) = sum_i( mu_{i|j} * x_i(k-1) )
  P_0j(k-1) = sum_i( mu_{i|j} * [ P_i(k-1) + (x_i - x_0j)(x_i - x_0j)^T ] )

Model Likelihood & Probability Update:
  Lambda_j(k) = N( y_j(k); 0, S_j(k) )
  mu_j(k) = (c_bar_j * Lambda_j(k)) / sum_m( c_bar_m * Lambda_m(k) )

Output Combination:
  x(k|k) = sum_j( mu_j(k) * x_j(k|k) )
  P(k|k) = sum_j( mu_j(k) * [ P_j(k|k) + (x_j - x)(x_j - x)^T ] )
"""

import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon

# Default acceleration noise standards for the 3 motion modes (m/s^2)
SIGMA_LOW  = 0.4   # Straight cruising / highway
SIGMA_MED  = 1.8   # Normal urban maneuvering
SIGMA_HIGH = 4.5   # Sharp cornering / rapid heading changes

# Markov Model Transition Probability Matrix Pi (M x M)
DEFAULT_TRANSITION_MATRIX = np.array([
    [0.92, 0.06, 0.02],   # From Low: stay Low 92%, switch Med 6%, switch High 2%
    [0.06, 0.88, 0.06],   # From Med: switch Low 6%, stay Med 88%, switch High 6%
    [0.02, 0.08, 0.90]    # From High: switch Low 2%, switch Med 8%, stay High 90%
])


def gaussian_likelihood(y, S):
    """Computes Gaussian probability density N(y; 0, S) for innovation vector y."""
    d = len(y)
    try:
        sign, logdet = np.linalg.slogdet(S)
        if sign <= 0:
            det_S = np.linalg.det(S)
            if det_S <= 1e-12:
                det_S = 1e-12
            inv_S = np.linalg.pinv(S)
            val = float(y.T @ inv_S @ y)
            denom = np.sqrt(((2 * np.pi) ** d) * det_S)
            return max(float(np.exp(-0.5 * val) / denom), 1e-30)
        else:
            inv_S = np.linalg.inv(S)
            val = float(y.T @ inv_S @ y)
            denom = np.exp(0.5 * (d * np.log(2 * np.pi) + logdet))
            return max(float(np.exp(-0.5 * val) / denom), 1e-30)
    except Exception:
        return 1e-30


def imm_filter_track(east, north, up, r_var, dt_arr,
                     sigmas=(SIGMA_LOW, SIGMA_MED, SIGMA_HIGH),
                     trans_matrix=DEFAULT_TRANSITION_MATRIX):
    """Executes 3-Model Interacting Multiple Model (IMM) Filter and IMM Backward Smoother.

    Returns
    -------
    dict:
        'imm_forward': (fe, fn, fu, fve, fvn, fvu)
        'imm_smooth':  (se, sn, su, sve, svn, svu)
        'model_probs': np.ndarray of shape (N, 3)
    """
    n = len(east)
    if n == 0:
        raise ValueError("Empty trajectory provided to IMM filter.")

    M = len(sigmas)  # Number of models (3)
    state_dim = 6
    obs_dim = 3

    H = np.zeros((obs_dim, state_dim))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    # Initial state per model
    x_init = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_init = np.eye(state_dim) * 10.0

    # Current model states & covariances
    x_m = [x_init.copy() for _ in range(M)]
    P_m = [P_init.copy() for _ in range(M)]

    # Model probabilities (initially equal 1/M)
    mu = np.full(M, 1.0 / M)

    # History storage
    x_imm_forward = np.zeros((n, state_dim))
    P_imm_forward = np.zeros((n, state_dim, state_dim))
    model_probs_history = np.zeros((n, M))

    # Storage for smoothing
    x_pred_hist = np.zeros((n, M, state_dim))
    P_pred_hist = np.zeros((n, M, state_dim, state_dim))
    x_filt_hist = np.zeros((n, M, state_dim))
    P_filt_hist = np.zeros((n, M, state_dim, state_dim))
    F_hist = np.zeros((n, state_dim, state_dim))

    x_imm_forward[0] = x_init
    P_imm_forward[0] = P_init
    model_probs_history[0] = mu
    for m in range(M):
        x_filt_hist[0, m] = x_init
        P_filt_hist[0, m] = P_init

    q_vals = [s ** 2 for s in sigmas]

    # --- 1. FORWARD IMM FILTERING PASS ---
    for k in range(1, n):
        dt = dt_arr[k]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0

        F = np.eye(state_dim)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F_hist[k] = F

        # Step 1: Model Interaction / Mixing
        c_bar = np.zeros(M)
        for j in range(M):
            c_bar[j] = np.sum(trans_matrix[:, j] * mu)

        mu_mix = np.zeros((M, M))
        for i in range(M):
            for j in range(M):
                mu_mix[i, j] = (trans_matrix[i, j] * mu[i]) / max(c_bar[j], 1e-12)

        x_0 = [np.zeros(state_dim) for _ in range(M)]
        P_0 = [np.zeros((state_dim, state_dim)) for _ in range(M)]

        for j in range(M):
            for i in range(M):
                x_0[j] += mu_mix[i, j] * x_m[i]
            for i in range(M):
                diff = (x_m[i] - x_0[j]).reshape(-1, 1)
                P_0[j] += mu_mix[i, j] * (P_m[i] + diff @ diff.T)

        # Step 2: Model-Specific Kalman Filter Updates
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        z = np.array([east[k], north[k], up[k]])
        R = np.eye(obs_dim) * max(r_var[k], 1e-6)

        likelihoods = np.zeros(M)

        for j in range(M):
            q_j = q_vals[j]
            Q_j = np.zeros((state_dim, state_dim))
            for p_idx, v_idx in [(0, 3), (1, 4), (2, 5)]:
                Q_j[p_idx, p_idx] = (dt4 / 4.0) * q_j
                Q_j[p_idx, v_idx] = (dt3 / 2.0) * q_j
                Q_j[v_idx, p_idx] = (dt3 / 2.0) * q_j
                Q_j[v_idx, v_idx] = dt2 * q_j

            # Predict
            x_p = F @ x_0[j]
            P_p = F @ P_0[j] @ F.T + Q_j
            x_pred_hist[k, j] = x_p
            P_pred_hist[k, j] = P_p

            # Update
            y = z - H @ x_p
            S = H @ P_p @ H.T + R
            try:
                inv_S = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                inv_S = np.linalg.pinv(S)

            K = P_p @ H.T @ inv_S
            x_m[j] = x_p + K @ y
            P_m[j] = (np.eye(state_dim) - K @ H) @ P_p

            x_filt_hist[k, j] = x_m[j]
            P_filt_hist[k, j] = P_m[j]

            # Likelihood
            likelihoods[j] = gaussian_likelihood(y, S)

        # Step 3: Model Probability Update
        mu_unnorm = c_bar * likelihoods
        total_lik = np.sum(mu_unnorm)
        if total_lik > 0 and np.isfinite(total_lik):
            mu = mu_unnorm / total_lik
        else:
            mu = c_bar / np.sum(c_bar)

        # Numerical safety floor for model probabilities
        mu = np.clip(mu, 1e-4, 1.0)
        mu /= np.sum(mu)
        model_probs_history[k] = mu

        # Step 4: Overall Output State Combination
        x_comb = np.zeros(state_dim)
        for j in range(M):
            x_comb += mu[j] * x_m[j]

        P_comb = np.zeros((state_dim, state_dim))
        for j in range(M):
            diff = (x_m[j] - x_comb).reshape(-1, 1)
            P_comb += mu[j] * (P_m[j] + diff @ diff.T)

        x_imm_forward[k] = x_comb
        P_imm_forward[k] = P_comb

    # --- 2. BACKWARD IMM-RTS SMOOTHING PASS ---
    x_imm_smooth = np.zeros((n, state_dim))
    x_smooth_m = np.zeros((n, M, state_dim))

    # Initialize at final epoch N-1
    for m in range(M):
        x_smooth_m[-1, m] = x_filt_hist[-1, m]
    x_imm_smooth[-1] = x_imm_forward[-1]

    for k in range(n - 2, -1, -1):
        F_next = F_hist[k + 1]
        x_smooth_k_comb = np.zeros(state_dim)

        for j in range(M):
            P_filt_kj = P_filt_hist[k, j]
            P_pred_next = P_pred_hist[k + 1, j]
            try:
                inv_P_pred = np.linalg.inv(P_pred_next)
            except np.linalg.LinAlgError:
                inv_P_pred = np.linalg.pinv(P_pred_next)

            C_j = P_filt_kj @ F_next.T @ inv_P_pred
            x_smooth_m[k, j] = x_filt_hist[k, j] + C_j @ (x_smooth_m[k + 1, j] - x_pred_hist[k + 1, j])
            x_smooth_k_comb += model_probs_history[k, j] * x_smooth_m[k, j]

        x_imm_smooth[k] = x_smooth_k_comb

    return {
        "imm_forward": (
            x_imm_forward[:, 0], x_imm_forward[:, 1], x_imm_forward[:, 2],
            x_imm_forward[:, 3], x_imm_forward[:, 4], x_imm_forward[:, 5]
        ),
        "imm_smooth": (
            x_imm_smooth[:, 0], x_imm_smooth[:, 1], x_imm_smooth[:, 2],
            x_imm_smooth[:, 3], x_imm_smooth[:, 4], x_imm_smooth[:, 5]
        ),
        "model_probs": model_probs_history,
        "cov_forward": P_imm_forward
    }


def run_imm_smoothing(input_csv, output_csv):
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

    res = imm_filter_track(east, north, up, r_var, dt_arr)

    fe, fn, fu, fve, fvn, fvu = res["imm_forward"]
    se, sn, su, sve, svn, svu = res["imm_smooth"]
    probs = res["model_probs"]

    df["imm_forward_lat"], df["imm_forward_lon"], df["imm_forward_height"] = local_enu_to_latlon(fe, fn, fu, ref_lat, ref_lon, ref_height)
    df["imm_smooth_lat"], df["imm_smooth_lon"], df["imm_smooth_height"] = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_height)

    df["imm_prob_low"]  = probs[:, 0]  # Straight cruising
    df["imm_prob_med"]  = probs[:, 1]  # Urban maneuvering
    df["imm_prob_high"] = probs[:, 2]  # Cornering / high turn rate

    has_truth = ("truth_lat" in df.columns and "truth_lon" in df.columns)
    if has_truth:
        df["imm_forward_horizontal_error_m"] = [
            horizontal_distance_m(df["imm_forward_lat"].iloc[i], df["imm_forward_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["imm_smooth_horizontal_error_m"] = [
            horizontal_distance_m(df["imm_smooth_lat"].iloc[i], df["imm_smooth_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["imm_smooth_vertical_error_m"] = (df["imm_smooth_height"] - df["truth_height"]).abs()
        df["imm_smooth_3d_error_m"] = np.sqrt(df["imm_smooth_horizontal_error_m"]**2 + df["imm_smooth_vertical_error_m"]**2)

    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python kalman_imm_filter.py <input_csv> <output_csv>")
        sys.exit(1)
    run_imm_smoothing(sys.argv[1], sys.argv[2])
