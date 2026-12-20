"""
experiment_v2_five_ideas.py

Standalone, pre-registered experimental benchmark testing 5 pure-software v2.0 ideas
on the 3 NRTK ground-truth calibration rounds (n=842 epochs) plus truth-free
stability checks on the two 10 KM field drives.

No production files are modified. All outputs are saved under results/v2_five_ideas/.

Ideas tested:
  1. Per-Stream Kalman/RTS with Huber Soft Gating (simultaneous & L5-first sequential)
  2. 2-Gear Vertical IMM (Flat q_v=0.01 vs Ramp q_v=0.30) on real drives & synthetic flyover
  3. 2-Mode IMM Bias Tracker (Clean locked vs Drift unlocked 9-state IMM-RTS)
  4. Unified Pure-Physics Stack (3-mode horizontal IMM + q_v=0.10 + NHC/ZUPT + IMM-RTS)
  5. Near-Real-Time Fixed-Lag RTS Curve (Lag = 0, 1, 2, 3, 5, 10, 20, full)

Usage:
    python src/experiment_v2_five_ideas.py
"""

import os
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd

from gnss_utils import horizontal_distance_m, latlon_to_local_enu, local_enu_to_latlon
from kalman_bias_rts_smoother import dual_stream_bias_rts_track
from kalman_imm_filter import (
    DEFAULT_TRANSITION_MATRIX,
    SIGMA_HIGH,
    SIGMA_LOW,
    SIGMA_MED,
    gaussian_likelihood,
    imm_filter_track,
)
from kalman_nhc_zupt_filter import (
    SIGMA_NHC_LAT,
    SIGMA_NHC_VERT,
    SIGMA_ZUPT,
    STOPPED_SPEED_THRESH,
    nhc_zupt_kalman_track,
)
from kalman_rts_smoother import rts_smooth_track
from statistical_validation import block_bootstrap_diff, rmse_metric
from train_fusion_model import load_round

OUT_DIR = Path("results/v2_five_ideas")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROUND_FILES = [
    ("Round 1", "data/processed/Round1 1026-1035/round1_fusion_dataset.csv", "data/processed/Round1 1026-1035/round1_baseline_error.csv"),
    ("Round 2", "data/processed/Round2 1049-1057/round2_fusion_dataset.csv", "data/processed/Round2 1049-1057/round2_baseline_error.csv"),
    ("Round 3", "data/processed/Round3 1105-1111/round3_fusion_dataset.csv", "data/processed/Round3 1105-1111/round3_baseline_error.csv"),
]

KM10_FILES = [
    ("10KM R1", "10 KM/Round 1/10km_aligned_fusion_dataset.csv"),
    ("10KM R2", "10 KM/Round 2/10km_aligned_fusion_dataset.csv"),
]

SPP_VAR = 100.0  # 10.0^2 m^2


def sym(P):
    return 0.5 * (P + P.T)


def joseph_update(xp, Pp, z, H, R):
    """Standard Kalman update using Joseph-form covariance update for numerical stability."""
    d = len(xp)
    y = z - H @ xp
    S = sym(H @ Pp @ H.T + R)
    try:
        inv_S = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        inv_S = np.linalg.pinv(S)
    K = Pp @ H.T @ inv_S
    xf = xp + K @ y
    I_KH = np.eye(d) - K @ H
    Pf = sym(I_KH @ Pp @ I_KH.T + K @ R @ K.T)
    return xf, Pf, y, S, inv_S


def build_cv_FQ(dt, q_h, q_v):
    """Builds 6x6 CV transition matrix F and process noise Q with separate H/V accel stds."""
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    qs = (q_h ** 2, q_h ** 2, q_v ** 2)
    dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
    Q = np.zeros((6, 6))
    for ax in range(3):
        Q[ax, ax] = 0.25 * dt4 * qs[ax]
        Q[ax, ax + 3] = Q[ax + 3, ax] = 0.5 * dt3 * qs[ax]
        Q[ax + 3, ax + 3] = dt2 * qs[ax]
    return F, Q


def rts_backward_6(x_filt, P_filt, x_pred, P_pred, F_mats):
    n, d = x_filt.shape
    x_smooth = np.zeros_like(x_filt)
    P_smooth = np.zeros_like(P_filt)
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]
    for k in range(n - 2, -1, -1):
        try:
            inv_P = np.linalg.inv(P_pred[k + 1])
        except np.linalg.LinAlgError:
            inv_P = np.linalg.pinv(P_pred[k + 1])
        C = P_filt[k] @ F_mats[k + 1].T @ inv_P
        x_smooth[k] = x_filt[k] + C @ (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = sym(P_filt[k] + C @ (P_smooth[k + 1] - P_pred[k + 1]) @ C.T)
    return x_smooth, P_smooth


def eval_errors_enu(se, sn, su, ref_lat, ref_lon, ref_h, tlat, tlon, th):
    lat, lon, h = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_h)
    eh = np.array([horizontal_distance_m(lat[i], lon[i], tlat[i], tlon[i]) for i in range(len(tlat))])
    ev = np.abs(h - th)
    return eh, ev


def boot_stats(base_h, base_v, cand_h, cand_v):
    base_3d = np.hypot(base_h, base_v)
    cand_3d = np.hypot(cand_h, cand_v)
    bh = block_bootstrap_diff(base_h, cand_h, metric_fn=rmse_metric, block_size=15, n_bootstraps=2000, seed=42)
    bv = block_bootstrap_diff(base_v, cand_v, metric_fn=rmse_metric, block_size=15, n_bootstraps=2000, seed=42)
    b3 = block_bootstrap_diff(base_3d, cand_3d, metric_fn=rmse_metric, block_size=15, n_bootstraps=2000, seed=42)
    return bh, bv, b3


def verdict_str(b):
    if b["ci_upper"] < 0:
        return "HELPS"
    if b["ci_lower"] > 0:
        return "HURTS"
    return "no clear effect"


def fmt_boot(b):
    return f"{b['observed_diff']:+.3f}m [{b['ci_lower']:+.3f}, {b['ci_upper']:+.3f}] ({verdict_str(b)})"


def assert_finite(name, *arrays):
    for a in arrays:
        arr = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Non-finite value detected in {name}")


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
def load_benchmark_rounds():
    rounds = []
    for r_name, f_path, b_path in ROUND_FILES:
        clean_df = load_round(f_path, b_path)
        bdf = pd.read_csv(b_path, parse_dates=["timestamp_utc"])
        df = clean_df[["timestamp_utc"]].merge(bdf, on="timestamp_utc", how="inner").sort_values("timestamp_utc").reset_index(drop=True)

        dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)
        dt_arr = np.where((~np.isfinite(dt_arr)) | (dt_arr <= 0), 1.0, dt_arr)

        var_b2b = ((df["b2b_std_x"] ** 2 + df["b2b_std_y"] ** 2 + df["b2b_std_z"] ** 2) / 3.0).clip(lower=1e-4).to_numpy()
        var_l5 = ((df["l5_std_x"] ** 2 + df["l5_std_y"] ** 2 + df["l5_std_z"] ** 2) / 3.0).clip(lower=1e-4).to_numpy()
        var_spp = np.full(len(df), SPP_VAR)
        rv6 = 1.0 / (1.0 / var_b2b + 1.0 / var_l5)

        ref_w = (df["weighted_lat"].iloc[0], df["weighted_lon"].iloc[0], df["weighted_height"].iloc[0])
        ew, nw, uw = latlon_to_local_enu(df["weighted_lat"].to_numpy(), df["weighted_lon"].to_numpy(), df["weighted_height"].to_numpy(), *ref_w)

        ref_l = (df["l5_lat"].iloc[0], df["l5_lon"].iloc[0], df["l5_height"].iloc[0])
        le, ln, lu = latlon_to_local_enu(df["l5_lat"].to_numpy(), df["l5_lon"].to_numpy(), df["l5_height"].to_numpy(), *ref_l)
        be, bn, bu = latlon_to_local_enu(df["b2b_lat"].to_numpy(), df["b2b_lon"].to_numpy(), df["b2b_height"].to_numpy(), *ref_l)
        pe, pn, pu = latlon_to_local_enu(df["spp_lat"].to_numpy(), df["spp_lon"].to_numpy(), df["spp_height"].to_numpy(), *ref_l)

        tlat = df["truth_lat"].to_numpy()
        tlon = df["truth_lon"].to_numpy()
        th = df["truth_height"].to_numpy()
        te, tn, tu = latlon_to_local_enu(tlat, tlon, th, *ref_w)

        rounds.append({
            "name": r_name,
            "n": len(df),
            "dt": dt_arr,
            "var_l5": var_l5,
            "var_b2b": var_b2b,
            "var_spp": var_spp,
            "rv6": rv6,
            "ref_w": ref_w,
            "z_w": (ew, nw, uw),
            "ref_l": ref_l,
            "z_l5": np.column_stack([le, ln, lu]),
            "z_b2b": np.column_stack([be, bn, bu]),
            "z_spp": np.column_stack([pe, pn, pu]),
            "tlat": tlat,
            "tlon": tlon,
            "th": th,
            "t_enu_w": (te, tn, tu),
        })
    return rounds


def load_10km_drives():
    drives = []
    req_cols = [
        "timestamp_utc", "weighted_lat", "weighted_lon", "weighted_height",
        "l5_lat", "l5_lon", "l5_height", "b2b_lat", "b2b_lon", "b2b_height",
        "spp_lat", "spp_lon", "spp_height",
        "b2b_std_x", "b2b_std_y", "b2b_std_z",
        "l5_std_x", "l5_std_y", "l5_std_z",
    ]
    for name, path in KM10_FILES:
        if not os.path.exists(path):
            print(f"[WARN] Missing 10KM file: {path}")
            continue
        df = pd.read_csv(path, parse_dates=["timestamp_utc"]).sort_values("timestamp_utc").reset_index(drop=True)
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"10KM dataset {path} missing columns: {missing}")
        df = df.dropna(subset=req_cols).reset_index(drop=True)
        dt_arr = np.insert(df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)
        dt_arr = np.where((~np.isfinite(dt_arr)) | (dt_arr <= 0), 1.0, dt_arr)

        var_b2b = ((df["b2b_std_x"] ** 2 + df["b2b_std_y"] ** 2 + df["b2b_std_z"] ** 2) / 3.0).clip(lower=1e-4).to_numpy()
        var_l5 = ((df["l5_std_x"] ** 2 + df["l5_std_y"] ** 2 + df["l5_std_z"] ** 2) / 3.0).clip(lower=1e-4).to_numpy()
        var_spp = np.full(len(df), SPP_VAR)
        rv6 = 1.0 / (1.0 / var_b2b + 1.0 / var_l5)

        ref_w = (df["weighted_lat"].iloc[0], df["weighted_lon"].iloc[0], df["weighted_height"].iloc[0])
        ew, nw, uw = latlon_to_local_enu(df["weighted_lat"].to_numpy(), df["weighted_lon"].to_numpy(), df["weighted_height"].to_numpy(), *ref_w)

        ref_l = (df["l5_lat"].iloc[0], df["l5_lon"].iloc[0], df["l5_height"].iloc[0])
        le, ln, lu = latlon_to_local_enu(df["l5_lat"].to_numpy(), df["l5_lon"].to_numpy(), df["l5_height"].to_numpy(), *ref_l)
        be, bn, bu = latlon_to_local_enu(df["b2b_lat"].to_numpy(), df["b2b_lon"].to_numpy(), df["b2b_height"].to_numpy(), *ref_l)
        pe, pn, pu = latlon_to_local_enu(df["spp_lat"].to_numpy(), df["spp_lon"].to_numpy(), df["spp_height"].to_numpy(), *ref_l)

        drives.append({
            "name": name,
            "n": len(df),
            "dt": dt_arr,
            "var_l5": var_l5,
            "var_b2b": var_b2b,
            "var_spp": var_spp,
            "rv6": rv6,
            "ref_w": ref_w,
            "z_w": (ew, nw, uw),
            "ref_l": ref_l,
            "z_l5": np.column_stack([le, ln, lu]),
            "z_b2b": np.column_stack([be, bn, bu]),
            "z_spp": np.column_stack([pe, pn, pu]),
        })
    return drives


# ---------------------------------------------------------------------------
# Idea #1: Per-Stream Kalman/RTS with Huber Soft Gating
# ---------------------------------------------------------------------------
def per_stream_huber_rts(z_l5, z_b2b, z_spp, var_l5, var_b2b, var_spp, dt_arr,
                         accel_noise_std=2.0, huber_c=2.795, mode="simultaneous"):
    """mode: 'simultaneous' (order-independent) or 'sequential' (L5 -> B2b -> SPP)."""
    n = len(z_l5)
    H3 = np.hstack([np.eye(3), np.zeros((3, 3))])
    H_stack = np.vstack([H3, H3, H3])

    x_pred = np.zeros((n, 6))
    P_pred = np.zeros((n, 6, 6))
    x_filt = np.zeros((n, 6))
    P_filt = np.zeros((n, 6, 6))
    F_mats = np.zeros((n, 6, 6))

    x_filt[0] = np.r_[z_l5[0], 0.0, 0.0, 0.0]
    P_filt[0] = np.eye(6) * 10.0
    x_pred[0] = x_filt[0]
    P_pred[0] = P_filt[0]
    F_mats[0] = np.eye(6)

    dw_counts = np.zeros(3, dtype=int)  # [L5, B2b, SPP]
    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        F, Q = build_cv_FQ(dt, accel_noise_std, accel_noise_std)
        F_mats[k] = F
        xp = F @ x_filt[k - 1]
        Pp = sym(F @ P_filt[k - 1] @ F.T + Q)
        x_pred[k] = xp
        P_pred[k] = Pp

        zs = [z_l5[k], z_b2b[k], z_spp[k]]
        vs = [max(var_l5[k], 1e-6), max(var_b2b[k], 1e-6), max(var_spp[k], 1e-6)]

        if mode == "simultaneous":
            r_effs = []
            for s in range(3):
                R_s = np.eye(3) * vs[s]
                y_s = zs[s] - H3 @ xp
                S_s = sym(H3 @ Pp @ H3.T + R_s)
                m_s = float(np.sqrt(max(0.0, y_s @ np.linalg.solve(S_s, y_s))))
                if np.isfinite(huber_c) and m_s > huber_c:
                    dw_counts[s] += 1
                    r_effs.append(vs[s] * (m_s / huber_c))
                else:
                    r_effs.append(vs[s])
            z_stack = np.concatenate(zs)
            R_stack = np.diag(np.repeat(r_effs, 3))
            xf, Pf, *_ = joseph_update(xp, Pp, z_stack, H_stack, R_stack)
        elif mode == "sequential":
            xc, Pc = xp.copy(), Pp.copy()
            for s in range(3):
                R_s = np.eye(3) * vs[s]
                y_s = zs[s] - H3 @ xc
                S_s = sym(H3 @ Pc @ H3.T + R_s)
                m_s = float(np.sqrt(max(0.0, y_s @ np.linalg.solve(S_s, y_s))))
                if np.isfinite(huber_c) and m_s > huber_c:
                    dw_counts[s] += 1
                    R_eff = R_s * (m_s / huber_c)
                else:
                    R_eff = R_s
                xc, Pc, *_ = joseph_update(xc, Pc, zs[s], H3, R_eff)
            xf, Pf = xc, Pc
        else:
            raise ValueError(f"Unknown mode: {mode}")

        x_filt[k] = xf
        P_filt[k] = Pf

    x_smooth, P_smooth = rts_backward_6(x_filt, P_filt, x_pred, P_pred, F_mats)
    return {
        "rts": (x_smooth[:, 0], x_smooth[:, 1], x_smooth[:, 2]),
        "dw_rates": dw_counts / max(1, n - 1),
    }


def run_idea1(rounds, drives, base_h_list, base_v_list):
    print("\n" + "=" * 88)
    print("IDEA #1: PER-STREAM KALMAN/RTS WITH HUBER SOFT GATING")
    print("=" * 88)
    base_ha = np.concatenate(base_h_list)
    base_va = np.concatenate(base_v_list)

    variants = [
        ("sim_inf", "simultaneous", np.inf),
        ("sim_c2.795", "simultaneous", 2.795),
        ("sim_c2.0", "simultaneous", 2.0),
        ("seq_c2.795", "sequential", 2.795),
    ]
    rows = []
    summary_entries = []

    for label, mode, c_val in variants:
        hs, vs = [], []
        r_info = []
        for r in rounds:
            res = per_stream_huber_rts(r["z_l5"], r["z_b2b"], r["z_spp"],
                                       r["var_l5"], r["var_b2b"], r["var_spp"],
                                       r["dt"], huber_c=c_val, mode=mode)
            se, sn, su = res["rts"]
            assert_finite(f"idea1:{label}:{r['name']}", se, sn, su)
            eh, ev = eval_errors_enu(se, sn, su, *r["ref_l"], r["tlat"], r["tlon"], r["th"])
            hs.append(eh)
            vs.append(ev)
            dw = res["dw_rates"]
            rows.append({
                "variant": label, "round": r["name"], "h_rmse": rmse_metric(eh), "v_rmse": rmse_metric(ev),
                "rmse_3d": rmse_metric(np.hypot(eh, ev)),
                "dw_l5_pct": 100 * dw[0], "dw_b2b_pct": 100 * dw[1], "dw_spp_pct": 100 * dw[2],
            })
            r_info.append(f"{r['name']}: H={rmse_metric(eh):.3f} V={rmse_metric(ev):.3f} (dw% L5/B2b/SPP={100*dw[0]:.1f}/{100*dw[1]:.1f}/{100*dw[2]:.1f})")

        ha, va = np.concatenate(hs), np.concatenate(vs)
        bh, bv, b3 = boot_stats(base_ha, base_va, ha, va)
        rows.append({
            "variant": label, "round": "POOLED", "h_rmse": rmse_metric(ha), "v_rmse": rmse_metric(va),
            "rmse_3d": rmse_metric(np.hypot(ha, va)),
            "h_ci": fmt_boot(bh), "v_ci": fmt_boot(bv), "d3_ci": fmt_boot(b3),
        })
        print(f"\n[{label}]")
        for line in r_info:
            print("  " + line)
        print(f"  POOLED: H={rmse_metric(ha):.3f}m V={rmse_metric(va):.3f}m 3D={rmse_metric(np.hypot(ha, va)):.3f}m")
        print(f"    dH: {fmt_boot(bh)}")
        print(f"    dV: {fmt_boot(bv)}")
        print(f"    d3: {fmt_boot(b3)}")
        if np.isfinite(c_val):
            summary_entries.append(("Idea1 " + label, "H", bh))
            summary_entries.append(("Idea1 " + label, "V", bv))
            summary_entries.append(("Idea1 " + label, "3D", b3))

    # 10 KM truth-free divergence check vs 6-state RTS
    print("\n  [10 KM stability vs 6-state RTS]")
    for d in drives:
        se6, sn6, su6, *_ = rts_smooth_track(*d["z_w"], d["rv6"], d["dt"], accel_noise_std=2.0)["rts"]
        lat6, lon6, h6 = local_enu_to_latlon(se6, sn6, su6, *d["ref_w"])
        for label, mode, c_val in [("sim_c2.795", "simultaneous", 2.795), ("seq_c2.795", "sequential", 2.795)]:
            res = per_stream_huber_rts(d["z_l5"], d["z_b2b"], d["z_spp"],
                                       d["var_l5"], d["var_b2b"], d["var_spp"],
                                       d["dt"], huber_c=c_val, mode=mode)
            lat1, lon1, h1 = local_enu_to_latlon(*res["rts"], *d["ref_l"])
            dh = np.array([horizontal_distance_m(lat1[i], lon1[i], lat6[i], lon6[i]) for i in range(d["n"])])
            dv = np.abs(h1 - h6)
            print(f"    {d['name']} {label}: H diff RMS={rmse_metric(dh):.3f}m max={dh.max():.3f}m | V diff RMS={rmse_metric(dv):.3f}m max={dv.max():.3f}m")

    pd.DataFrame(rows).to_csv(OUT_DIR / "idea1_per_stream_huber.csv", index=False)
    return summary_entries


# ---------------------------------------------------------------------------
# Idea #2: 2-Gear Vertical IMM
# ---------------------------------------------------------------------------
def vertical_2mode_imm_rts(up, r_var, dt_arr, sigmas=(0.01, 0.30),
                          Pi=np.array([[0.95, 0.05], [0.10, 0.90]])):
    """Decoupled 2-state [U, vU] 2-mode IMM + IMM-RTS smoother."""
    n = len(up)
    M = 2
    H = np.array([[1.0, 0.0]])
    x_m = [np.array([up[0], 0.0]) for _ in range(M)]
    P_m = [np.eye(2) * 10.0 for _ in range(M)]
    mu = np.array([0.5, 0.5])

    xf_hist = np.zeros((n, M, 2))
    Pf_hist = np.zeros((n, M, 2, 2))
    xp_hist = np.zeros((n, M, 2))
    Pp_hist = np.zeros((n, M, 2, 2))
    F_hist = np.zeros((n, 2, 2))
    mu_hist = np.zeros((n, M))

    for j in range(M):
        xf_hist[0, j] = x_m[j]
        Pf_hist[0, j] = P_m[j]
    mu_hist[0] = mu
    F_hist[0] = np.eye(2)

    q_vals = [s ** 2 for s in sigmas]
    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        F = np.array([[1.0, dt], [0.0, 1.0]])
        F_hist[k] = F

        c_bar = Pi.T @ mu
        mu_mix = (Pi * mu[:, None]) / np.maximum(c_bar[None, :], 1e-12)

        x0 = [sum(mu_mix[i, j] * x_m[i] for i in range(M)) for j in range(M)]
        P0 = [sum(mu_mix[i, j] * (P_m[i] + np.outer(x_m[i] - x0[j], x_m[i] - x0[j])) for i in range(M)) for j in range(M)]

        z = np.array([up[k]])
        R = np.array([[max(r_var[k], 1e-6)]])
        lik = np.zeros(M)
        for j in range(M):
            qj = q_vals[j]
            Q = qj * np.array([[0.25 * dt ** 4, 0.5 * dt ** 3], [0.5 * dt ** 3, dt ** 2]])
            xp = F @ x0[j]
            Pp = sym(F @ P0[j] @ F.T + Q)
            xp_hist[k, j], Pp_hist[k, j] = xp, Pp
            xf, Pf, y, S, _ = joseph_update(xp, Pp, z, H, R)
            x_m[j], P_m[j] = xf, Pf
            xf_hist[k, j], Pf_hist[k, j] = xf, Pf
            lik[j] = gaussian_likelihood(y, S)

        mu_un = c_bar * lik
        tot = np.sum(mu_un)
        mu = mu_un / tot if (tot > 0 and np.isfinite(tot)) else c_bar / np.sum(c_bar)
        mu = np.clip(mu, 1e-4, 1.0)
        mu /= np.sum(mu)
        mu_hist[k] = mu

    xs_m = np.zeros((n, M, 2))
    for j in range(M):
        xs_m[-1, j] = xf_hist[-1, j]
    u_smooth = np.zeros(n)
    u_smooth[-1] = np.sum(mu_hist[-1] * xs_m[-1, :, 0])
    for k in range(n - 2, -1, -1):
        Fk1 = F_hist[k + 1]
        for j in range(M):
            try:
                inv_Pp = np.linalg.inv(Pp_hist[k + 1, j])
            except np.linalg.LinAlgError:
                inv_Pp = np.linalg.pinv(Pp_hist[k + 1, j])
            C = Pf_hist[k, j] @ Fk1.T @ inv_Pp
            xs_m[k, j] = xf_hist[k, j] + C @ (xs_m[k + 1, j] - xp_hist[k + 1, j])
        u_smooth[k] = np.sum(mu_hist[k] * xs_m[k, :, 0])
    return u_smooth, mu_hist


def run_idea2(rounds, base_v_list):
    print("\n" + "=" * 88)
    print("IDEA #2: 2-GEAR VERTICAL IMM (q_v = 0.01 Flat vs 0.30 Ramp)")
    print("=" * 88)
    base_va = np.concatenate(base_v_list)
    rows = []

    methods = [
        ("fixed_q0.01", lambda u, rv, dt: (rts_smooth_track(np.zeros_like(u), np.zeros_like(u), u, rv, dt, accel_noise_std=0.01)["rts"][2], None)),
        ("fixed_q0.05", lambda u, rv, dt: (rts_smooth_track(np.zeros_like(u), np.zeros_like(u), u, rv, dt, accel_noise_std=0.05)["rts"][2], None)),
        ("fixed_q0.10", lambda u, rv, dt: (rts_smooth_track(np.zeros_like(u), np.zeros_like(u), u, rv, dt, accel_noise_std=0.10)["rts"][2], None)),
        ("fixed_q2.00", lambda u, rv, dt: (rts_smooth_track(np.zeros_like(u), np.zeros_like(u), u, rv, dt, accel_noise_std=2.0)["rts"][2], None)),
        ("v_imm_0.01_0.30", lambda u, rv, dt: vertical_2mode_imm_rts(u, rv, dt)),
    ]

    summary_entries = []
    for label, fn in methods:
        vs_real = []
        print(f"\n[{label}]")
        for r in rounds:
            u_z = r["z_w"][2]
            u_t = r["t_enu_w"][2]
            u_s, mu = fn(u_z, r["rv6"], r["dt"])
            assert_finite(f"idea2:{label}:{r['name']}", u_s)
            ev = np.abs(u_s - u_t)
            vs_real.append(ev)

            # Synthetic +6m / 20s cosine flyover (matches experiment_qup_grid.py)
            m = r["n"]
            s0 = m // 3
            ramp = np.zeros(m)
            ramp[s0:s0 + 20] = 3.0 * (1.0 - np.cos(np.pi * np.arange(20) / 19.0))
            ramp[s0 + 20:] = 6.0
            u_sr, mu_r = fn(u_z + ramp, r["rv6"], r["dt"])
            sl = slice(s0, s0 + 30)
            ev_syn = np.abs(u_sr[sl] - (u_t[sl] + ramp[sl]))

            p_ramp_real = float(np.mean(mu[:, 1])) if mu is not None else np.nan
            p_ramp_in = float(np.mean(mu_r[sl, 1])) if mu_r is not None else np.nan
            mask_out = np.ones(m, bool)
            mask_out[sl] = False
            p_ramp_out = float(np.mean(mu_r[mask_out, 1])) if mu_r is not None else np.nan

            rows.append({
                "method": label, "round": r["name"],
                "real_v_rmse": rmse_metric(ev), "syn_ramp_v_rmse": rmse_metric(ev_syn),
                "p_ramp_real": p_ramp_real, "p_ramp_in": p_ramp_in, "p_ramp_out": p_ramp_out,
            })
            extra = f" | P(Ramp) real={p_ramp_real:.2f} in={p_ramp_in:.2f} out={p_ramp_out:.2f}" if mu is not None else ""
            print(f"  {r['name']}: real V={rmse_metric(ev):.3f}m | synth ramp V={rmse_metric(ev_syn):.3f}m{extra}")

        va = np.concatenate(vs_real)
        bv = block_bootstrap_diff(base_va, va, metric_fn=rmse_metric, block_size=15, n_bootstraps=2000, seed=42)
        print(f"  POOLED real V={rmse_metric(va):.3f}m | dV vs q=2.0: {fmt_boot(bv)}")
        rows.append({"method": label, "round": "POOLED", "real_v_rmse": rmse_metric(va), "v_ci": fmt_boot(bv)})
        if label == "v_imm_0.01_0.30":
            summary_entries.append(("Idea2 v_imm_0.01_0.30", "V", bv))

    pd.DataFrame(rows).to_csv(OUT_DIR / "idea2_vertical_imm.csv", index=False)
    return summary_entries


# ---------------------------------------------------------------------------
# Idea #3: 2-Mode IMM Bias Tracker (9-State Clean vs Drift)
# ---------------------------------------------------------------------------
def imm_bias_rts_track(z_l5, z_b2b, var_l5, var_b2b, dt_arr,
                       accel_noise_std=2.0,
                       Pi=np.array([[0.96, 0.04], [0.04, 0.96]])):
    n = len(z_l5)
    M = 2
    d = 9
    H = np.zeros((6, d))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0
    H[3, 0] = H[3, 6] = 1.0
    H[4, 1] = H[4, 7] = 1.0
    H[5, 2] = H[5, 8] = 1.0

    # Mode 0: Clean sky (bias locked near zero)
    # Mode 1: Drift/convergence (exact kalman_bias_rts_smoother.py params)
    mode_params = [
        {"tau": 1.0, "qb_h": 1e-4, "qb_v": 1e-4, "init_bv": 1e-4},
        {"tau": 30.0, "qb_h": 0.02, "qb_v": 0.05, "init_bv": 0.5},
    ]

    x_init = np.array([z_l5[0, 0], z_l5[0, 1], z_l5[0, 2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    x_m = [x_init.copy() for _ in range(M)]
    P_m = [
        np.diag([10.0] * 6 + [mp["init_bv"], mp["init_bv"], mp["init_bv"] * (2.0 if j == 1 else 1.0)])
        for j, mp in enumerate(mode_params)
    ]
    mu = np.array([0.5, 0.5])

    xf_hist = np.zeros((n, M, d))
    Pf_hist = np.zeros((n, M, d, d))
    xp_hist = np.zeros((n, M, d))
    Pp_hist = np.zeros((n, M, d, d))
    F_hist = np.zeros((n, M, d, d))
    mu_hist = np.zeros((n, M))

    for j in range(M):
        xf_hist[0, j] = x_m[j]
        Pf_hist[0, j] = P_m[j]
        F_hist[0, j] = np.eye(d)
    mu_hist[0] = mu

    q = accel_noise_std ** 2
    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4

        c_bar = Pi.T @ mu
        mu_mix = (Pi * mu[:, None]) / np.maximum(c_bar[None, :], 1e-12)
        x0 = [sum(mu_mix[i, j] * x_m[i] for i in range(M)) for j in range(M)]
        P0 = [sym(sum(mu_mix[i, j] * (P_m[i] + np.outer(x_m[i] - x0[j], x_m[i] - x0[j])) for i in range(M))) for j in range(M)]

        z = np.concatenate([z_l5[k], z_b2b[k]])
        vl, vb = max(var_l5[k], 1e-4), max(var_b2b[k], 1e-4)
        R = np.diag([vl, vl, vl, vb, vb, vb])

        lik = np.zeros(M)
        for j, mp in enumerate(mode_params):
            F = np.eye(d)
            F[0, 3] = F[1, 4] = F[2, 5] = dt
            phi = float(np.exp(-dt / mp["tau"]))
            F[6, 6] = F[7, 7] = F[8, 8] = phi
            F_hist[k, j] = F

            Q = np.zeros((d, d))
            for ax in range(3):
                Q[ax, ax] = 0.25 * dt4 * q
                Q[ax, ax + 3] = Q[ax + 3, ax] = 0.5 * dt3 * q
                Q[ax + 3, ax + 3] = dt2 * q
            Q[6, 6] = (mp["qb_h"] ** 2) * dt
            Q[7, 7] = (mp["qb_h"] ** 2) * dt
            Q[8, 8] = (mp["qb_v"] ** 2) * dt

            xp = F @ x0[j]
            Pp = sym(F @ P0[j] @ F.T + Q)
            xp_hist[k, j], Pp_hist[k, j] = xp, Pp
            xf, Pf, y, S, _ = joseph_update(xp, Pp, z, H, R)
            x_m[j], P_m[j] = xf, Pf
            xf_hist[k, j], Pf_hist[k, j] = xf, Pf
            lik[j] = gaussian_likelihood(y, S)

        mu_un = c_bar * lik
        tot = np.sum(mu_un)
        mu = mu_un / tot if (tot > 0 and np.isfinite(tot)) else c_bar / np.sum(c_bar)
        mu = np.clip(mu, 1e-4, 1.0)
        mu /= np.sum(mu)
        mu_hist[k] = mu

    xs_m = np.zeros((n, M, d))
    for j in range(M):
        xs_m[-1, j] = xf_hist[-1, j]
    x_smooth = np.zeros((n, d))
    x_smooth[-1] = sum(mu_hist[-1, j] * xs_m[-1, j] for j in range(M))
    for k in range(n - 2, -1, -1):
        for j in range(M):
            try:
                inv_Pp = np.linalg.inv(Pp_hist[k + 1, j])
            except np.linalg.LinAlgError:
                inv_Pp = np.linalg.pinv(Pp_hist[k + 1, j])
            C = Pf_hist[k, j] @ F_hist[k + 1, j].T @ inv_Pp
            xs_m[k, j] = xf_hist[k, j] + C @ (xs_m[k + 1, j] - xp_hist[k + 1, j])
        x_smooth[k] = sum(mu_hist[k, j] * xs_m[k, j] for j in range(M))

    return {
        "rts": (x_smooth[:, 0], x_smooth[:, 1], x_smooth[:, 2]),
        "mu": mu_hist,
    }


def run_idea3(rounds, drives, base_h_list, base_v_list):
    print("\n" + "=" * 88)
    print("IDEA #3: 2-MODE IMM BIAS TRACKER (Clean Locked vs Drift Unlocked 9-State)")
    print("=" * 88)
    base_ha = np.concatenate(base_h_list)
    base_va = np.concatenate(base_v_list)
    rows = []
    summary_entries = []

    for label in ["rts9_always_on", "imm_bias_2mode"]:
        hs, vs = [], []
        print(f"\n[{label}]")
        for r in rounds:
            if label == "rts9_always_on":
                res = dual_stream_bias_rts_track(
                    r["z_l5"][:, 0], r["z_l5"][:, 1], r["z_l5"][:, 2],
                    r["z_b2b"][:, 0], r["z_b2b"][:, 1], r["z_b2b"][:, 2],
                    r["var_l5"], r["var_b2b"], r["dt"],
                )
                se, sn, su = res["rts"][:3]
                p_drift = np.nan
            else:
                res = imm_bias_rts_track(r["z_l5"], r["z_b2b"], r["var_l5"], r["var_b2b"], r["dt"])
                se, sn, su = res["rts"]
                p_drift = float(np.mean(res["mu"][:, 1]))
            assert_finite(f"idea3:{label}:{r['name']}", se, sn, su)
            eh, ev = eval_errors_enu(se, sn, su, *r["ref_l"], r["tlat"], r["tlon"], r["th"])
            hs.append(eh)
            vs.append(ev)
            rows.append({
                "method": label, "round": r["name"],
                "h_rmse": rmse_metric(eh), "v_rmse": rmse_metric(ev),
                "rmse_3d": rmse_metric(np.hypot(eh, ev)), "mean_p_drift": p_drift,
            })
            extra = f" | mean P(Drift)={p_drift:.3f}" if np.isfinite(p_drift) else ""
            print(f"  {r['name']}: H={rmse_metric(eh):.3f}m V={rmse_metric(ev):.3f}m 3D={rmse_metric(np.hypot(eh, ev)):.3f}m{extra}")

        ha, va = np.concatenate(hs), np.concatenate(vs)
        bh, bv, b3 = boot_stats(base_ha, base_va, ha, va)
        print(f"  POOLED: H={rmse_metric(ha):.3f}m V={rmse_metric(va):.3f}m 3D={rmse_metric(np.hypot(ha, va)):.3f}m")
        print(f"    dH: {fmt_boot(bh)}")
        print(f"    dV: {fmt_boot(bv)}")
        print(f"    d3: {fmt_boot(b3)}")
        rows.append({
            "method": label, "round": "POOLED",
            "h_rmse": rmse_metric(ha), "v_rmse": rmse_metric(va),
            "rmse_3d": rmse_metric(np.hypot(ha, va)),
            "h_ci": fmt_boot(bh), "v_ci": fmt_boot(bv), "d3_ci": fmt_boot(b3),
        })
        if label == "imm_bias_2mode":
            summary_entries.append(("Idea3 imm_bias_2mode", "H", bh))
            summary_entries.append(("Idea3 imm_bias_2mode", "V", bv))
            summary_entries.append(("Idea3 imm_bias_2mode", "3D", b3))

    # 10 KM stability
    print("\n  [10 KM stability vs 6-state RTS]")
    for d in drives:
        se6, sn6, su6, *_ = rts_smooth_track(*d["z_w"], d["rv6"], d["dt"], accel_noise_std=2.0)["rts"]
        lat6, lon6, h6 = local_enu_to_latlon(se6, sn6, su6, *d["ref_w"])
        res = imm_bias_rts_track(d["z_l5"], d["z_b2b"], d["var_l5"], d["var_b2b"], d["dt"])
        lat3, lon3, h3 = local_enu_to_latlon(*res["rts"], *d["ref_l"])
        dh = np.array([horizontal_distance_m(lat3[i], lon3[i], lat6[i], lon6[i]) for i in range(d["n"])])
        dv = np.abs(h3 - h6)
        print(f"    {d['name']}: mean P(Drift)={res['mu'][:, 1].mean():.3f} | H diff RMS={rmse_metric(dh):.3f}m max={dh.max():.3f}m | V diff RMS={rmse_metric(dv):.3f}m max={dv.max():.3f}m")

    pd.DataFrame(rows).to_csv(OUT_DIR / "idea3_imm_bias.csv", index=False)
    return summary_entries


# ---------------------------------------------------------------------------
# Idea #4: Unified Pure-Physics Stack (IMM + NHC/ZUPT + q_v=0.10 + IMM-RTS)
# ---------------------------------------------------------------------------
def unified_imm_nhc_zupt_rts(east, north, up, r_var, dt_arr,
                             sigmas_h=(SIGMA_LOW, SIGMA_MED, SIGMA_HIGH),
                             sigma_v=0.10,
                             trans_matrix=DEFAULT_TRANSITION_MATRIX):
    n = len(east)
    M = len(sigmas_h)
    d = 6
    H_pos = np.hstack([np.eye(3), np.zeros((3, 3))])

    headings_deg = np.zeros(n)
    for i in range(1, n):
        de, dn = east[i] - east[i - 1], north[i] - north[i - 1]
        if np.hypot(de, dn) > 0.1:
            headings_deg[i] = (np.degrees(np.arctan2(de, dn)) + 360.0) % 360.0
        else:
            headings_deg[i] = headings_deg[i - 1]
    headings_deg[0] = headings_deg[1] if n > 1 else 0.0

    x_init = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_init = np.eye(d) * 10.0
    x_m = [x_init.copy() for _ in range(M)]
    P_m = [P_init.copy() for _ in range(M)]
    mu = np.full(M, 1.0 / M)

    xf_hist = np.zeros((n, M, d))
    Pf_hist = np.zeros((n, M, d, d))
    xp_hist = np.zeros((n, M, d))
    Pp_hist = np.zeros((n, M, d, d))
    F_hist = np.zeros((n, d, d))
    mu_hist = np.zeros((n, M))

    for j in range(M):
        xf_hist[0, j] = x_init
        Pf_hist[0, j] = P_init
    F_hist[0] = np.eye(d)
    mu_hist[0] = mu

    H_zupt = np.zeros((3, d))
    H_zupt[0, 3] = H_zupt[1, 4] = H_zupt[2, 5] = 1.0
    z_zupt = np.zeros(3)
    R_zupt = np.eye(3) * (SIGMA_ZUPT ** 2)
    R_nhc = np.diag([SIGMA_NHC_LAT ** 2, SIGMA_NHC_VERT ** 2])
    z_nhc = np.zeros(2)

    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        F = np.eye(d)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F_hist[k] = F

        c_bar = trans_matrix.T @ mu
        mu_mix = (trans_matrix * mu[:, None]) / np.maximum(c_bar[None, :], 1e-12)
        x0 = [sum(mu_mix[i, j] * x_m[i] for i in range(M)) for j in range(M)]
        P0 = [sym(sum(mu_mix[i, j] * (P_m[i] + np.outer(x_m[i] - x0[j], x_m[i] - x0[j])) for i in range(M))) for j in range(M)]

        z = np.array([east[k], north[k], up[k]])
        R = np.eye(3) * max(r_var[k], 1e-6)
        lik = np.zeros(M)

        for j in range(M):
            _, Qj = build_cv_FQ(dt, sigmas_h[j], sigma_v)
            xp = F @ x0[j]
            Pp = sym(F @ P0[j] @ F.T + Qj)
            xp_hist[k, j], Pp_hist[k, j] = xp, Pp

            xc, Pc, y, S, _ = joseph_update(xp, Pp, z, H_pos, R)
            lik[j] = gaussian_likelihood(y, S)

            # NHC / ZUPT pseudo-measurement
            if np.hypot(xc[3], xc[4]) < STOPPED_SPEED_THRESH:
                xc, Pc, *_ = joseph_update(xc, Pc, z_zupt, H_zupt, R_zupt)
            else:
                th_rad = np.radians(headings_deg[k])
                H_nhc = np.zeros((2, d))
                H_nhc[0, 3] = np.cos(th_rad)
                H_nhc[0, 4] = -np.sin(th_rad)
                H_nhc[1, 5] = 1.0
                xc, Pc, *_ = joseph_update(xc, Pc, z_nhc, H_nhc, R_nhc)

            x_m[j], P_m[j] = xc, Pc
            xf_hist[k, j], Pf_hist[k, j] = xc, Pc

        mu_un = c_bar * lik
        tot = np.sum(mu_un)
        mu = mu_un / tot if (tot > 0 and np.isfinite(tot)) else c_bar / np.sum(c_bar)
        mu = np.clip(mu, 1e-4, 1.0)
        mu /= np.sum(mu)
        mu_hist[k] = mu

    xs_m = np.zeros((n, M, d))
    for j in range(M):
        xs_m[-1, j] = xf_hist[-1, j]
    x_smooth = np.zeros((n, d))
    x_smooth[-1] = sum(mu_hist[-1, j] * xs_m[-1, j] for j in range(M))
    for k in range(n - 2, -1, -1):
        Fk1 = F_hist[k + 1]
        for j in range(M):
            try:
                inv_Pp = np.linalg.inv(Pp_hist[k + 1, j])
            except np.linalg.LinAlgError:
                inv_Pp = np.linalg.pinv(Pp_hist[k + 1, j])
            C = Pf_hist[k, j] @ Fk1.T @ inv_Pp
            xs_m[k, j] = xf_hist[k, j] + C @ (xs_m[k + 1, j] - xp_hist[k + 1, j])
        x_smooth[k] = sum(mu_hist[k, j] * xs_m[k, j] for j in range(M))

    return x_smooth[:, 0], x_smooth[:, 1], x_smooth[:, 2]


def run_idea4(rounds, base_h_list, base_v_list):
    print("\n" + "=" * 88)
    print("IDEA #4: UNIFIED PURE-PHYSICS STACK ABLATION (IMM + NHC/ZUPT + q_v=0.10 + RTS)")
    print("=" * 88)
    base_ha = np.concatenate(base_h_list)
    base_va = np.concatenate(base_v_list)
    rows = []
    summary_entries = []

    def rts_qv010(e, n, u, rv, dt):
        se, sn, _ = rts_smooth_track(e, n, u, rv, dt, accel_noise_std=2.0)["rts"][:3]
        _, _, su = rts_smooth_track(e, n, u, rv, dt, accel_noise_std=0.10)["rts"][:3]
        return se, sn, su

    methods = [
        ("rts6_plain", lambda e, n, u, rv, dt: rts_smooth_track(e, n, u, rv, dt, accel_noise_std=2.0)["rts"][:3]),
        ("imm_rts", lambda e, n, u, rv, dt: imm_filter_track(e, n, u, rv, dt)["imm_smooth"][:3]),
        ("nhc_zupt_rts", lambda e, n, u, rv, dt: nhc_zupt_kalman_track(e, n, u, rv, dt, accel_noise_std=2.0)["rts"][:3]),
        ("rts_qv0.10", rts_qv010),
        ("unified_stack", lambda e, n, u, rv, dt: unified_imm_nhc_zupt_rts(e, n, u, rv, dt, sigma_v=0.10)),
    ]

    for label, fn in methods:
        hs, vs = [], []
        print(f"\n[{label}]")
        for r in rounds:
            se, sn, su = fn(*r["z_w"], r["rv6"], r["dt"])
            assert_finite(f"idea4:{label}:{r['name']}", se, sn, su)
            eh, ev = eval_errors_enu(se, sn, su, *r["ref_w"], r["tlat"], r["tlon"], r["th"])
            hs.append(eh)
            vs.append(ev)
            rows.append({
                "method": label, "round": r["name"],
                "h_rmse": rmse_metric(eh), "v_rmse": rmse_metric(ev),
                "rmse_3d": rmse_metric(np.hypot(eh, ev)),
            })
            print(f"  {r['name']}: H={rmse_metric(eh):.3f}m V={rmse_metric(ev):.3f}m 3D={rmse_metric(np.hypot(eh, ev)):.3f}m")

        ha, va = np.concatenate(hs), np.concatenate(vs)
        bh, bv, b3 = boot_stats(base_ha, base_va, ha, va)
        print(f"  POOLED: H={rmse_metric(ha):.3f}m V={rmse_metric(va):.3f}m 3D={rmse_metric(np.hypot(ha, va)):.3f}m")
        if label != "rts6_plain":
            print(f"    dH: {fmt_boot(bh)}")
            print(f"    dV: {fmt_boot(bv)}")
            print(f"    d3: {fmt_boot(b3)}")
        rows.append({
            "method": label, "round": "POOLED",
            "h_rmse": rmse_metric(ha), "v_rmse": rmse_metric(va),
            "rmse_3d": rmse_metric(np.hypot(ha, va)),
            "h_ci": fmt_boot(bh), "v_ci": fmt_boot(bv), "d3_ci": fmt_boot(b3),
        })
        if label == "unified_stack":
            summary_entries.append(("Idea4 unified_stack", "H", bh))
            summary_entries.append(("Idea4 unified_stack", "V", bv))
            summary_entries.append(("Idea4 unified_stack", "3D", b3))

    # Check unified_stack vs plain RTS on synthetic +6m / 20s flyover
    print("\n  [Unified Stack vs Plain RTS on synthetic +6m / 20s flyover]")
    for r in rounds:
        m = r["n"]
        s0 = m // 3
        ramp = np.zeros(m)
        ramp[s0:s0 + 20] = 3.0 * (1.0 - np.cos(np.pi * np.arange(20) / 19.0))
        ramp[s0 + 20:] = 6.0
        ew, nw, uw = r["z_w"]
        sl = slice(s0, s0 + 30)
        tu_r = r["t_enu_w"][2][sl] + ramp[sl]
        su_plain = rts_smooth_track(ew, nw, uw + ramp, r["rv6"], r["dt"], accel_noise_std=2.0)["rts"][2][sl]
        su_uni = unified_imm_nhc_zupt_rts(ew, nw, uw + ramp, r["rv6"], r["dt"], sigma_v=0.10)[2][sl]
        print(f"    {r['name']}: plain V={rmse_metric(np.abs(su_plain - tu_r)):.3f}m | unified V={rmse_metric(np.abs(su_uni - tu_r)):.3f}m")

    pd.DataFrame(rows).to_csv(OUT_DIR / "idea4_unified_stack.csv", index=False)
    return summary_entries


# ---------------------------------------------------------------------------
# Idea #5: Near-Real-Time Fixed-Lag RTS Curve
# ---------------------------------------------------------------------------
def fixed_lag_rts_track(east, north, up, r_var, dt_arr, lag, accel_noise_std=2.0):
    n = len(east)
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    x_pred = np.zeros((n, 6))
    P_pred = np.zeros((n, 6, 6))
    x_filt = np.zeros((n, 6))
    P_filt = np.zeros((n, 6, 6))
    F_mats = np.zeros((n, 6, 6))

    x_filt[0] = np.array([east[0], north[0], up[0], 0.0, 0.0, 0.0])
    P_filt[0] = np.eye(6) * 10.0
    x_pred[0] = x_filt[0]
    P_pred[0] = P_filt[0]
    F_mats[0] = np.eye(6)

    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        F, Q = build_cv_FQ(dt, accel_noise_std, accel_noise_std)
        F_mats[k] = F
        xp = F @ x_filt[k - 1]
        Pp = sym(F @ P_filt[k - 1] @ F.T + Q)
        x_pred[k], P_pred[k] = xp, Pp
        z = np.array([east[k], north[k], up[k]])
        R = np.eye(3) * max(r_var[k], 1e-6)
        xf, Pf, *_ = joseph_update(xp, Pp, z, H, R)
        x_filt[k], P_filt[k] = xf, Pf

    if lag == 0:
        return x_filt[:, :3]
    if lag < 0:
        xs, _ = rts_backward_6(x_filt, P_filt, x_pred, P_pred, F_mats)
        return xs[:, :3]

    # Exact causal fixed-lag RTS: x_hat[k | min(k+L, n-1)]
    out = np.zeros((n, 3))
    inv_Pp = [np.linalg.pinv(P_pred[j]) if j > 0 else np.eye(6) for j in range(n)]
    for k in range(n):
        end = min(k + lag, n - 1)
        x_b = x_filt[end]
        for j in range(end - 1, k - 1, -1):
            C = P_filt[j] @ F_mats[j + 1].T @ inv_Pp[j + 1]
            x_b = x_filt[j] + C @ (x_b - x_pred[j + 1])
        out[k] = x_b[:3]
    return out


def run_idea5(rounds):
    print("\n" + "=" * 88)
    print("IDEA #5: NEAR-REAL-TIME FIXED-LAG RTS CURVE")
    print("=" * 88)
    lags = [0, 1, 2, 3, 5, 10, 20, -1]
    rows = []
    pooled_by_lag = {}

    for lag in lags:
        hs, vs = [], []
        t0 = time.perf_counter()
        n_tot = 0
        for r in rounds:
            pos = fixed_lag_rts_track(*r["z_w"], r["rv6"], r["dt"], lag=lag, accel_noise_std=2.0)
            assert_finite(f"idea5:lag{lag}:{r['name']}", pos)
            eh, ev = eval_errors_enu(pos[:, 0], pos[:, 1], pos[:, 2], *r["ref_w"], r["tlat"], r["tlon"], r["th"])
            hs.append(eh)
            vs.append(ev)
            n_tot += r["n"]
            rows.append({
                "lag_s": "full" if lag < 0 else lag, "round": r["name"],
                "h_rmse": rmse_metric(eh), "v_rmse": rmse_metric(ev),
                "rmse_3d": rmse_metric(np.hypot(eh, ev)),
            })
        ms_per_ep = 1000.0 * (time.perf_counter() - t0) / n_tot
        ha, va = np.concatenate(hs), np.concatenate(vs)
        pooled_by_lag[lag] = (rmse_metric(ha), rmse_metric(va), rmse_metric(np.hypot(ha, va)), ms_per_ep)

    h0, v0, _, _ = pooled_by_lag[0]
    hf, vf, _, _ = pooled_by_lag[-1]
    gain_h_full = h0 - hf
    gain_v_full = v0 - vf

    print(f"  {'Lag':>6s} | {'H RMSE':>7s} | {'%H Gain':>7s} | {'V RMSE':>7s} | {'%V Gain':>7s} | {'3D RMSE':>7s} | {'ms/epoch':>8s}")
    print("  " + "-" * 68)
    for lag in lags:
        h, v, d3, ms = pooled_by_lag[lag]
        pct_h = 100.0 * (h0 - h) / gain_h_full if gain_h_full > 1e-9 else 0.0
        pct_v = 100.0 * (v0 - v) / gain_v_full if gain_v_full > 1e-9 else 0.0
        lab = "full" if lag < 0 else f"{lag}s"
        print(f"  {lab:>6s} | {h:6.3f}m | {pct_h:6.1f}% | {v:6.3f}m | {pct_v:6.1f}% | {d3:6.3f}m | {ms:8.3f}")
        rows.append({
            "lag_s": "full" if lag < 0 else lag, "round": "POOLED",
            "h_rmse": h, "v_rmse": v, "rmse_3d": d3,
            "pct_h_gain": pct_h, "pct_v_gain": pct_v, "ms_per_epoch": ms,
        })

    pd.DataFrame(rows).to_csv(OUT_DIR / "idea5_fixed_lag_rts.csv", index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    rounds = load_benchmark_rounds()
    drives = load_10km_drives()
    print(f"Loaded {len(rounds)} calibration rounds (total n={sum(r['n'] for r in rounds)}) and {len(drives)} 10 KM drives.")

    # Baseline sanity check (6-state RTS)
    base_h_list, base_v_list = [], []
    print("\n[Sanity Check: 6-State RTS baseline vs bias_rts_benchmark_summary.csv]")
    for r in rounds:
        se, sn, su, *_ = rts_smooth_track(*r["z_w"], r["rv6"], r["dt"], accel_noise_std=2.0)["rts"]
        eh, ev = eval_errors_enu(se, sn, su, *r["ref_w"], r["tlat"], r["tlon"], r["th"])
        base_h_list.append(eh)
        base_v_list.append(ev)
        print(f"  {r['name']} (n={r['n']}): H={rmse_metric(eh):.4f}m | V={rmse_metric(ev):.4f}m")
    bh_all = rmse_metric(np.concatenate(base_h_list))
    bv_all = rmse_metric(np.concatenate(base_v_list))
    print(f"  POOLED (n={len(np.concatenate(base_h_list))}): H={bh_all:.4f}m | V={bv_all:.4f}m (expected ~1.237m / 1.644m)")
    if abs(bh_all - 1.237) > 0.01 or abs(bv_all - 1.644) > 0.01:
        raise RuntimeError(f"Sanity check mismatch: got H={bh_all:.4f}, V={bv_all:.4f}")

    summary = []
    summary.extend(run_idea1(rounds, drives, base_h_list, base_v_list))
    summary.extend(run_idea2(rounds, base_v_list))
    summary.extend(run_idea3(rounds, drives, base_h_list, base_v_list))
    summary.extend(run_idea4(rounds, base_h_list, base_v_list))
    run_idea5(rounds)

    sum_rows = [
        {
            "idea": idea,
            "axis": axis,
            "base_rmse_m": b["observed_metric_a"],
            "cand_rmse_m": b["observed_metric_b"],
            "diff_m": b["observed_diff"],
            "ci_lower_m": b["ci_lower"],
            "ci_upper_m": b["ci_upper"],
            "verdict": verdict_str(b),
        }
        for idea, axis, b in summary
    ]
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "summary.csv", index=False)

    print("\n" + "=" * 88)
    print("MASTER SUMMARY (negative diff = error reduced; 15-epoch block bootstrap, 95% CI)")
    print("=" * 88)
    print(sum_df.round(3).to_string(index=False))
    print(f"\nAll CSV outputs saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
