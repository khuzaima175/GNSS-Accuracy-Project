"""
factor_graph_optimizer.py

GLOBAL FACTOR GRAPH & MAXIMUM A POSTERIORI (MAP) TRAJECTORY OPTIMIZER

--------------------------------------------------------------------------
THEORETICAL FOUNDATION & GLOBAL GRAPH OPTIMIZATION
--------------------------------------------------------------------------
Sequential filters (Kalman, IMM) update states epoch-by-epoch.
A Factor Graph Optimizer (FGO) solves for the entire vehicle trajectory
X* = {x_0, x_1, ..., x_{N-1}} simultaneously across the full drive.

It formulates a Global Maximum A Posteriori (MAP) Non-Linear Least Squares problem:
  X* = argmin_X [ J_obs(X) + J_kin(X) + J_smooth(X) ]

Where:
1. Measurement Factors J_obs:
   sum_{k=0}^{N-1} || p_k - z_k ||_{R_k}^2
   (Anchors trajectory to Stage 1 inverse-variance multi-GNSS fixes)

2. Kinematic Velocity Factors J_kin:
   sum_{k=1}^{N-1} || p_k - (p_{k-1} + v_{k-1} * dt_k) ||_{Q_k}^2
   (Enforces Newtonian motion continuity between adjacent nodes)

3. Curvature / Smoothness Regularization Factors J_smooth:
   sum_{k=1}^{N-2} lambda_smooth * || p_{k-1} - 2*p_k + p_{k+1} ||^2
   (Penalizes non-physical trajectory jerk and suppresses high-frequency GNSS noise)

--------------------------------------------------------------------------
SPARSE MATRIX SOLUTION
--------------------------------------------------------------------------
Because kinematics are linear in local Cartesian ENU coordinates, the entire
graph forms a block-banded sparse linear system:
  (A.T @ Omega @ A) @ X* = A.T @ Omega @ Z
Solved directly and exactly using sparse Cholesky / LU decomposition (scipy.sparse).
"""

import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon

DEFAULT_SMOOTH_WEIGHT = 0.05  # Calibrated jerk smoothing weight
DEFAULT_KINEMATIC_WEIGHT = 0.20  # Calibrated acceleration smoothing weight


def optimize_factor_graph_1d(z, r_var, dt_arr, smooth_weight=DEFAULT_SMOOTH_WEIGHT, kin_weight=DEFAULT_KINEMATIC_WEIGHT):
    """Solves the 1D sparse factor graph optimization using true Minimum-Acceleration & Minimum-Jerk Splines."""
    n = len(z)
    if n < 4:
        return z.copy()

    n_obs = n
    n_acc = n - 2
    n_jerk = n - 3
    total_factors = n_obs + n_acc + n_jerk

    row_ind = []
    col_ind = []
    data = []
    rhs = np.zeros(total_factors)
    weights = np.zeros(total_factors)

    curr_row = 0

    # 1. Measurement Factors
    for k in range(n):
        row_ind.append(curr_row)
        col_ind.append(k)
        data.append(1.0)
        rhs[curr_row] = z[k]
        weights[curr_row] = 1.0 / np.sqrt(max(r_var[k], 1e-4))
        curr_row += 1

    # 2. Constant-Velocity Prior (Minimizing Acceleration jumps)
    for k in range(1, n - 1):
        dt1 = max(dt_arr[k], 0.1)
        dt2 = max(dt_arr[k + 1], 0.1)
        w1 = 1.0 / dt1
        w2 = 1.0 / dt2
        row_ind.extend([curr_row, curr_row, curr_row])
        col_ind.extend([k - 1, k, k + 1])
        data.extend([w1, -(w1 + w2), w2])
        rhs[curr_row] = 0.0
        weights[curr_row] = kin_weight
        curr_row += 1

    # 3. Minimum Jerk Spline Regularization
    for k in range(2, n - 1):
        row_ind.extend([curr_row, curr_row, curr_row, curr_row])
        col_ind.extend([k - 2, k - 1, k, k + 1])
        data.extend([-1.0, 3.0, -3.0, 1.0])
        rhs[curr_row] = 0.0
        weights[curr_row] = smooth_weight
        curr_row += 1

    # Construct Sparse Matrix A and Weight Matrix W
    A = sparse.csr_matrix((data, (row_ind, col_ind)), shape=(total_factors, n))
    W = sparse.diags(weights)

    # Normal Equations: (A.T @ W^2 @ A) @ x* = A.T @ W^2 @ rhs
    A_weighted = W @ A
    rhs_weighted = W @ rhs

    H_mat = A_weighted.T @ A_weighted
    g_vec = A_weighted.T @ rhs_weighted

    # Solve sparse linear system
    x_opt = spsolve(H_mat, g_vec)
    return x_opt




def factor_graph_optimize_trajectory(east, north, up, r_var, dt_arr,
                                     smooth_weight=DEFAULT_SMOOTH_WEIGHT,
                                     kin_weight=DEFAULT_KINEMATIC_WEIGHT):
    """Executes 3D Global Factor Graph Optimization over local ENU trajectory."""
    opt_e = optimize_factor_graph_1d(east, r_var, dt_arr, smooth_weight=smooth_weight, kin_weight=kin_weight)
    opt_n = optimize_factor_graph_1d(north, r_var, dt_arr, smooth_weight=smooth_weight, kin_weight=kin_weight)
    opt_u = optimize_factor_graph_1d(up, r_var, dt_arr, smooth_weight=smooth_weight * 1.5, kin_weight=kin_weight)
    return opt_e, opt_n, opt_u


def run_factor_graph_smoothing(input_csv, output_csv, smooth_weight=DEFAULT_SMOOTH_WEIGHT):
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

    # Solve global MAP factor graph
    opt_e, opt_n, opt_u = factor_graph_optimize_trajectory(
        east, north, up, r_var, dt_arr, smooth_weight=smooth_weight
    )

    df["fgo_opt_lat"], df["fgo_opt_lon"], df["fgo_opt_height"] = local_enu_to_latlon(
        opt_e, opt_n, opt_u, ref_lat, ref_lon, ref_height
    )

    has_truth = ("truth_lat" in df.columns and "truth_lon" in df.columns)
    if has_truth:
        df["fgo_horizontal_error_m"] = [
            horizontal_distance_m(df["fgo_opt_lat"].iloc[i], df["fgo_opt_lon"].iloc[i],
                                  df["truth_lat"].iloc[i], df["truth_lon"].iloc[i])
            for i in range(len(df))
        ]
        df["fgo_vertical_error_m"] = (df["fgo_opt_height"] - df["truth_height"]).abs()
        df["fgo_3d_error_m"] = np.sqrt(df["fgo_horizontal_error_m"]**2 + df["fgo_vertical_error_m"]**2)

    df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python factor_graph_optimizer.py <input_csv> <output_csv> [smooth_weight]")
        sys.exit(1)
    weight = float(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_SMOOTH_WEIGHT
    run_factor_graph_smoothing(sys.argv[1], sys.argv[2], smooth_weight=weight)
