"""
kalman_bias_rts_smoother.py

9-State Dual-Channel Inter-Stream Bias-Tracking RTS Smoother (Pure-Physics Research Module).

Instead of fusing L5 and PPP-B2b statically per epoch before filtering, this state-space
estimator tracks a 9-element state vector in local ENU coordinates:
    x = [e, n, u, ve, vn, vu, be, bn, bu]^T

where (be, bn, bu) is a slowly varying first-order Gauss-Markov bias on the BeiDou PPP-B2b
stream relative to the ionosphere-free dual-frequency L5 stream:
    z_L5  = [e, n, u]^T + v_L5
    z_B2b = [e + be, n + bn, u + bu]^T + v_B2b

During nominal open-sky epochs, the bias stays near zero and both streams reinforce each other.
During PPP-B2b convergence transients (e.g., Round 3), the bias state absorbs B2b's drift so it
does not pull the estimated vehicle trajectory off-course. Zero ML and zero ground-truth labels
are used.

Usage:
    python src/kalman_bias_rts_smoother.py
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd

from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon
from kalman_rts_smoother import rts_smooth_track
from statistical_validation import block_bootstrap_diff, rmse_metric, wilcoxon_paired_test
from train_fusion_model import load_round


def dual_stream_bias_rts_track(
    l5_e,
    l5_n,
    l5_u,
    b2b_e,
    b2b_n,
    b2b_u,
    var_l5,
    var_b2b,
    dt_arr,
    accel_noise_std=2.0,
    q_bias_h=0.02,
    q_bias_v=0.05,
    tau_bias=30.0,
    init_b_var=0.5,
):
    """Runs 9-state dual-channel KF + Rauch-Tung-Striebel backward smoother."""
    l5_e = np.asarray(l5_e, dtype=float)
    l5_n = np.asarray(l5_n, dtype=float)
    l5_u = np.asarray(l5_u, dtype=float)
    b2b_e = np.asarray(b2b_e, dtype=float)
    b2b_n = np.asarray(b2b_n, dtype=float)
    b2b_u = np.asarray(b2b_u, dtype=float)
    var_l5 = np.clip(np.asarray(var_l5, dtype=float), 1e-4, None)
    var_b2b = np.clip(np.asarray(var_b2b, dtype=float), 1e-4, None)
    dt_arr = np.asarray(dt_arr, dtype=float)

    n = len(l5_e)
    if n == 0:
        raise ValueError("Empty trajectory provided to 9-state bias RTS smoother.")

    state_dim = 9
    H = np.zeros((6, state_dim))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    H[3, 0] = H[3, 6] = 1.0
    H[4, 1] = H[4, 7] = 1.0
    H[5, 2] = H[5, 8] = 1.0

    x_pred = np.zeros((n, state_dim))
    P_pred = np.zeros((n, state_dim, state_dim))
    x_filt = np.zeros((n, state_dim))
    P_filt = np.zeros((n, state_dim, state_dim))
    F_mats = np.zeros((n, state_dim, state_dim))

    x_init = np.array([l5_e[0], l5_n[0], l5_u[0], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    P_init = np.diag([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, init_b_var, init_b_var, init_b_var * 2.0])

    x_filt[0] = x_init
    P_filt[0] = P_init
    x_pred[0] = x_init
    P_pred[0] = P_init
    F_mats[0] = np.eye(state_dim)

    q = accel_noise_std ** 2
    eye9 = np.eye(state_dim)

    for k in range(1, n):
        dt = dt_arr[k]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0

        F = np.eye(state_dim)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        phi = float(np.exp(-dt / tau_bias)) if tau_bias > 0 else 1.0
        F[6, 6] = F[7, 7] = F[8, 8] = phi
        F_mats[k] = F

        Q = np.zeros((state_dim, state_dim))
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        for ax in range(3):
            Q[ax, ax] = 0.25 * dt4 * q
            Q[ax, ax + 3] = Q[ax + 3, ax] = 0.5 * dt3 * q
            Q[ax + 3, ax + 3] = dt2 * q
        Q[6, 6] = (q_bias_h ** 2) * dt
        Q[7, 7] = (q_bias_h ** 2) * dt
        Q[8, 8] = (q_bias_v ** 2) * dt

        xp = F @ x_filt[k - 1]
        Pp = F @ P_filt[k - 1] @ F.T + Q
        x_pred[k] = xp
        P_pred[k] = Pp

        z = np.array([l5_e[k], l5_n[k], l5_u[k], b2b_e[k], b2b_n[k], b2b_u[k]])
        R = np.diag([var_l5[k], var_l5[k], var_l5[k], var_b2b[k], var_b2b[k], var_b2b[k]])

        y = z - H @ xp
        S = H @ Pp @ H.T + R
        try:
            inv_S = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            inv_S = np.linalg.pinv(S)

        K = Pp @ H.T @ inv_S
        x_filt[k] = xp + K @ y
        P_filt[k] = (eye9 - K @ H) @ Pp

    x_smooth = np.zeros((n, state_dim))
    P_smooth = np.zeros((n, state_dim, state_dim))
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for k in range(n - 2, -1, -1):
        F_next = F_mats[k + 1]
        P_p_next = P_pred[k + 1]
        try:
            inv_P = np.linalg.inv(P_p_next)
        except np.linalg.LinAlgError:
            inv_P = np.linalg.pinv(P_p_next)

        C_k = P_filt[k] @ F_next.T @ inv_P
        x_smooth[k] = x_filt[k] + C_k @ (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = P_filt[k] + C_k @ (P_smooth[k + 1] - P_p_next) @ C_k.T

    return {
        "forward": (
            x_filt[:, 0], x_filt[:, 1], x_filt[:, 2],
            x_filt[:, 3], x_filt[:, 4], x_filt[:, 5],
        ),
        "rts": (
            x_smooth[:, 0], x_smooth[:, 1], x_smooth[:, 2],
            x_smooth[:, 3], x_smooth[:, 4], x_smooth[:, 5],
        ),
        "bias_rts": (x_smooth[:, 6], x_smooth[:, 7], x_smooth[:, 8]),
        "cov_forward": P_filt,
        "cov_rts": P_smooth,
    }


def main():
    print("=" * 80)
    print(" 🛰️ 9-STATE DUAL-CHANNEL B2B BIAS-TRACKING RTS SMOOTHER BENCHMARK (n=842)")
    print("=" * 80)

    round_files = [
        ("Round 1", "data/processed/Round1 1026-1035/round1_fusion_dataset.csv", "data/processed/Round1 1026-1035/round1_baseline_error.csv"),
        ("Round 2", "data/processed/Round2 1049-1057/round2_fusion_dataset.csv", "data/processed/Round2 1049-1057/round2_baseline_error.csv"),
        ("Round 3", "data/processed/Round3 1105-1111/round3_fusion_dataset.csv", "data/processed/Round3 1105-1111/round3_baseline_error.csv"),
    ]

    summary_rows = []
    s1_h_all, s1_v_all = [], []
    r6_h_all, r6_v_all = [], []
    r9_h_all, r9_v_all = [], []

    for r_name, f_path, b_path in round_files:
        clean_df = load_round(f_path, b_path)
        bdf = pd.read_csv(b_path, parse_dates=["timestamp_utc"])
        df = clean_df[["timestamp_utc"]].merge(bdf, on="timestamp_utc", how="inner").sort_values("timestamp_utc").reset_index(drop=True)

        tlat = df["truth_lat"].to_numpy()
        tlon = df["truth_lon"].to_numpy()
        th = df["truth_height"].to_numpy()

        s1_h = df["weighted_horizontal_error_m"].to_numpy()
        s1_v = df["weighted_vertical_error_m"].to_numpy()
        s1_h_all.append(s1_h)
        s1_v_all.append(s1_v)

        dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)
        dt_arr = np.where((~np.isfinite(dt_arr)) | (dt_arr <= 0), 1.0, dt_arr)
        var_b2b = ((df["b2b_std_x"] ** 2 + df["b2b_std_y"] ** 2 + df["b2b_std_z"] ** 2) / 3.0).clip(lower=1e-6).to_numpy()
        var_l5 = ((df["l5_std_x"] ** 2 + df["l5_std_y"] ** 2 + df["l5_std_z"] ** 2) / 3.0).clip(lower=1e-6).to_numpy()

        # 6-State RTS on Stage 1
        ref_w_lat, ref_w_lon, ref_w_h = df["weighted_lat"].iloc[0], df["weighted_lon"].iloc[0], df["weighted_height"].iloc[0]
        e6, n6, u6 = latlon_to_local_enu(df["weighted_lat"].to_numpy(), df["weighted_lon"].to_numpy(), df["weighted_height"].to_numpy(), ref_w_lat, ref_w_lon, ref_w_h)
        rv6 = 1.0 / (1.0 / var_b2b + 1.0 / var_l5)
        se6, sn6, su6, *_ = rts_smooth_track(e6, n6, u6, rv6, dt_arr, accel_noise_std=2.0)["rts"]
        lat6, lon6, h6 = local_enu_to_latlon(se6, sn6, su6, ref_w_lat, ref_w_lon, ref_w_h)
        r6_h = np.array([horizontal_distance_m(lat6[i], lon6[i], tlat[i], tlon[i]) for i in range(len(df))])
        r6_v = np.abs(h6 - th)
        r6_h_all.append(r6_h)
        r6_v_all.append(r6_v)

        # 9-State Dual-Channel Bias RTS
        ref_l_lat, ref_l_lon, ref_l_h = df["l5_lat"].iloc[0], df["l5_lon"].iloc[0], df["l5_height"].iloc[0]
        le, ln, lu = latlon_to_local_enu(df["l5_lat"].to_numpy(), df["l5_lon"].to_numpy(), df["l5_height"].to_numpy(), ref_l_lat, ref_l_lon, ref_l_h)
        be, bn, bu = latlon_to_local_enu(df["b2b_lat"].to_numpy(), df["b2b_lon"].to_numpy(), df["b2b_height"].to_numpy(), ref_l_lat, ref_l_lon, ref_l_h)
        res9 = dual_stream_bias_rts_track(le, ln, lu, be, bn, bu, var_l5, var_b2b, dt_arr)
        se9, sn9, su9, *_ = res9["rts"]
        lat9, lon9, h9 = local_enu_to_latlon(se9, sn9, su9, ref_l_lat, ref_l_lon, ref_l_h)
        r9_h = np.array([horizontal_distance_m(lat9[i], lon9[i], tlat[i], tlon[i]) for i in range(len(df))])
        r9_v = np.abs(h9 - th)
        r9_h_all.append(r9_h)
        r9_v_all.append(r9_v)

        print(f"▶ {r_name} (n={len(df)}): Stage1 H={rmse_metric(s1_h):.3f}m V={rmse_metric(s1_v):.3f}m | 6-St RTS H={rmse_metric(r6_h):.3f}m V={rmse_metric(r6_v):.3f}m | 9-St Bias RTS H={rmse_metric(r9_h):.3f}m V={rmse_metric(r9_v):.3f}m")
        summary_rows.append({
            "round": r_name, "n_epochs": len(df),
            "stage1_horiz_rms_m": rmse_metric(s1_h), "stage1_vert_rms_m": rmse_metric(s1_v),
            "rts6_horiz_rms_m": rmse_metric(r6_h), "rts6_vert_rms_m": rmse_metric(r6_v),
            "rts9_horiz_rms_m": rmse_metric(r9_h), "rts9_vert_rms_m": rmse_metric(r9_v),
            "rts9_3d_rms_m": np.hypot(rmse_metric(r9_h), rmse_metric(r9_v)),
        })

    s1_ha, s1_va = np.concatenate(s1_h_all), np.concatenate(s1_v_all)
    r6_ha, r6_va = np.concatenate(r6_h_all), np.concatenate(r6_v_all)
    r9_ha, r9_va = np.concatenate(r9_h_all), np.concatenate(r9_v_all)

    s1_3d, r6_3d, r9_3d = np.hypot(s1_ha, s1_va), np.hypot(r6_ha, r6_va), np.hypot(r9_ha, r9_va)
    b_h = block_bootstrap_diff(r6_ha, r9_ha, metric_fn=rmse_metric, block_size=15)
    b_v = block_bootstrap_diff(r6_va, r9_va, metric_fn=rmse_metric, block_size=15)
    b_3 = block_bootstrap_diff(r6_3d, r9_3d, metric_fn=rmse_metric, block_size=15)
    w_3 = wilcoxon_paired_test(r6_3d, r9_3d)

    print("\n=== POOLED RESULTS (n=842) ===")
    print(f"  Stage 1 Physics    : H={rmse_metric(s1_ha):.3f}m | V={rmse_metric(s1_va):.3f}m | 3D={rmse_metric(s1_3d):.3f}m")
    print(f"  6-State RTS        : H={rmse_metric(r6_ha):.3f}m | V={rmse_metric(r6_va):.3f}m | 3D={rmse_metric(r6_3d):.3f}m")
    print(f"  9-State Bias RTS   : H={rmse_metric(r9_ha):.3f}m | V={rmse_metric(r9_va):.3f}m | 3D={rmse_metric(r9_3d):.3f}m")
    print(f"  vs 6-State RTS     : ΔH={b_h['observed_diff']:+.3f}m (sig={b_h['is_significant']}), ΔV={b_v['observed_diff']:+.3f}m (sig={b_v['is_significant']}), Δ3D={b_3['observed_diff']:+.3f}m (95% CI [{b_3['ci_lower']:+.3f}, {b_3['ci_upper']:+.3f}], sig={b_3['is_significant']}, Wilcoxon p={w_3['p_value']:.2e})")

    summary_rows.append({
        "round": "POOLED (n=842)", "n_epochs": len(r9_ha),
        "stage1_horiz_rms_m": rmse_metric(s1_ha), "stage1_vert_rms_m": rmse_metric(s1_va),
        "rts6_horiz_rms_m": rmse_metric(r6_ha), "rts6_vert_rms_m": rmse_metric(r6_va),
        "rts9_horiz_rms_m": rmse_metric(r9_ha), "rts9_vert_rms_m": rmse_metric(r9_va),
        "rts9_3d_rms_m": rmse_metric(r9_3d),
    })
    out_csv = Path("results/bias_rts_benchmark_summary.csv")
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print(f"\n✓ Exported: {out_csv}")


if __name__ == "__main__":
    main()
