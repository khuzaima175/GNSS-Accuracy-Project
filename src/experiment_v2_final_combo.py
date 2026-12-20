"""
experiment_v2_final_combo.py

Standalone final ablation combining the 3 proven pure-physics winners from v2_five_ideas:
  1. Simultaneous Per-Stream Huber Soft Gating (sim_c2.795, chi2_3 95% bound)
  2. NHC_LAT + ZUPT (NO NHC_VERT, to preserve flyover climbing) + q_v = 0.10
  3. Near-Real-Time Fixed-Lag RTS (Lag = 3 s) vs Full Offline RTS

Evaluated on all 3 required checks:
  (a) Real NRTK calibration rounds (n=842) with 15-epoch block bootstrap (2000 resamples)
  (b) Synthetic +6 m / 20 s cosine flyover ramp check (proving NHC_VERT removal)
  (c) 10 KM blind field drives (truth-free stability & divergence vs 6-state RTS)

No production files are modified. All CSV outputs are saved under results/v2_final_combo/.

Usage:
    python src/experiment_v2_final_combo.py
"""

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

from experiment_v2_five_ideas import (
    assert_finite,
    boot_stats,
    build_cv_FQ,
    eval_errors_enu,
    fmt_boot,
    joseph_update,
    load_10km_drives,
    load_benchmark_rounds,
    rts_backward_6,
    sym,
    verdict_str,
)
from gnss_utils import horizontal_distance_m, local_enu_to_latlon
from kalman_nhc_zupt_filter import (
    SIGMA_NHC_LAT,
    SIGMA_NHC_VERT,
    SIGMA_ZUPT,
    STOPPED_SPEED_THRESH,
)
from kalman_rts_smoother import rts_smooth_track
from statistical_validation import block_bootstrap_diff, rmse_metric

OUT_DIR = Path("results/v2_final_combo")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HUBER_C = 2.795  # sqrt(7.815), theoretical 95% chi^2_3 bound
Q_H_DEFAULT = 2.0
Q_V_FINAL = 0.10


def _causal_fixed_lag_positions(x_filt, P_filt, x_pred, P_pred, F_mats, lag):
    """Exact causal fixed-lag RTS smoother: x_hat[k | min(k+lag, n-1)]."""
    n = len(x_filt)
    if lag == 0:
        return x_filt[:, :3].copy()
    if lag < 0:
        xs, _ = rts_backward_6(x_filt, P_filt, x_pred, P_pred, F_mats)
        return xs[:, :3]

    out = np.zeros((n, 3))
    inv_Pp = [None] * n
    for j in range(1, n):
        try:
            inv_Pp[j] = np.linalg.inv(P_pred[j])
        except np.linalg.LinAlgError:
            inv_Pp[j] = np.linalg.pinv(P_pred[j])

    for k in range(n):
        end = min(k + lag, n - 1)
        x_b = x_filt[end]
        for j in range(end - 1, k - 1, -1):
            C = P_filt[j] @ F_mats[j + 1].T @ inv_Pp[j + 1]
            x_b = x_filt[j] + C @ (x_b - x_pred[j + 1])
        out[k] = x_b[:3]
    return out


def run_single_stream_filter(
    east,
    north,
    up,
    r_var,
    dt_arr,
    q_h=Q_H_DEFAULT,
    q_v=Q_H_DEFAULT,
    use_nhc_lat=False,
    use_nhc_vert=False,
    use_zupt=False,
    lag=-1,
):
    """6-state CV Kalman + optional NHC_LAT / NHC_VERT / ZUPT + Fixed-Lag or Full RTS on Stage-1 z_w."""
    n = len(east)
    H_pos = np.hstack([np.eye(3), np.zeros((3, 3))])
    H_zupt = np.zeros((3, 6))
    H_zupt[0, 3] = H_zupt[1, 4] = H_zupt[2, 5] = 1.0
    z_zupt = np.zeros(3)
    R_zupt = np.eye(3) * (SIGMA_ZUPT ** 2)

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

    heading_rad = 0.0
    zupt_count = 0
    nhc_count = 0

    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        F, Q = build_cv_FQ(dt, q_h, q_v)
        F_mats[k] = F
        xp = F @ x_filt[k - 1]
        Pp = sym(F @ P_filt[k - 1] @ F.T + Q)
        x_pred[k] = xp
        P_pred[k] = Pp

        z = np.array([east[k], north[k], up[k]])
        R = np.eye(3) * max(r_var[k], 1e-6)
        xc, Pc, *_ = joseph_update(xp, Pp, z, H_pos, R)

        # Causal heading update from filtered displacement
        de = xc[0] - x_filt[k - 1, 0]
        dn = xc[1] - x_filt[k - 1, 1]
        if np.hypot(de, dn) > 0.1:
            heading_rad = float(np.arctan2(de, dn))

        if use_zupt or use_nhc_lat or use_nhc_vert:
            speed_h = float(np.hypot(xc[3], xc[4]))
            if use_zupt and speed_h < STOPPED_SPEED_THRESH:
                xc, Pc, *_ = joseph_update(xc, Pc, z_zupt, H_zupt, R_zupt)
                zupt_count += 1
            elif use_nhc_lat or use_nhc_vert:
                rows_h = []
                vars_r = []
                if use_nhc_lat:
                    row = np.zeros(6)
                    row[3] = np.cos(heading_rad)
                    row[4] = -np.sin(heading_rad)
                    rows_h.append(row)
                    vars_r.append(SIGMA_NHC_LAT ** 2)
                if use_nhc_vert:
                    row = np.zeros(6)
                    row[5] = 1.0
                    rows_h.append(row)
                    vars_r.append(SIGMA_NHC_VERT ** 2)
                H_nhc = np.vstack(rows_h)
                z_nhc = np.zeros(len(rows_h))
                R_nhc = np.diag(vars_r)
                xc, Pc, *_ = joseph_update(xc, Pc, z_nhc, H_nhc, R_nhc)
                nhc_count += 1

        x_filt[k] = xc
        P_filt[k] = Pc

    pos = _causal_fixed_lag_positions(x_filt, P_filt, x_pred, P_pred, F_mats, lag)
    denom = max(1, n - 1)
    return {
        "pos": (pos[:, 0], pos[:, 1], pos[:, 2]),
        "dw_rates": np.zeros(3),
        "zupt_rate": zupt_count / denom,
        "nhc_rate": nhc_count / denom,
    }


def run_per_stream_combo(
    z_l5,
    z_b2b,
    z_spp,
    var_l5,
    var_b2b,
    var_spp,
    dt_arr,
    q_h=Q_H_DEFAULT,
    q_v=Q_V_FINAL,
    huber_c=HUBER_C,
    q_v_gate=None,
    use_nhc_lat=True,
    use_nhc_vert=False,
    use_zupt=True,
    lag=-1,
):
    """
    6-state CV Kalman with:
      - Simultaneous Per-Stream Huber Soft Gating (L5, B2b, SPP)
      - Optional q_v_gate: vertical accel std used ONLY for Huber Mahalanobis gate
        covariance (prevents tight q_v=0.10 from causing false vertical/3D Huber rejections)
      - Optional NHC_LAT (without NHC_VERT by default) + ZUPT
      - Anisotropic process noise (q_h, q_v)
      - Exact causal Fixed-Lag RTS (lag >= 0) or Full Offline RTS (lag = -1)
    """
    n = len(z_l5)
    H3 = np.hstack([np.eye(3), np.zeros((3, 3))])
    H_stack = np.vstack([H3, H3, H3])

    H_zupt = np.zeros((3, 6))
    H_zupt[0, 3] = H_zupt[1, 4] = H_zupt[2, 5] = 1.0
    z_zupt = np.zeros(3)
    R_zupt = np.eye(3) * (SIGMA_ZUPT ** 2)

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
    zupt_count = 0
    nhc_count = 0
    heading_rad = 0.0

    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        F, Q = build_cv_FQ(dt, q_h, q_v)
        F_mats[k] = F
        xp = F @ x_filt[k - 1]
        Pp = sym(F @ P_filt[k - 1] @ F.T + Q)
        x_pred[k] = xp
        P_pred[k] = Pp

        zs = [z_l5[k], z_b2b[k], z_spp[k]]
        vs = [max(var_l5[k], 1e-6), max(var_b2b[k], 1e-6), max(var_spp[k], 1e-6)]

        # Simultaneous order-independent Huber check against prior (xp, Pp_gate)
        if q_v_gate is not None:
            _, Q_gate = build_cv_FQ(dt, q_h, q_v_gate)
            Pp_gate = sym(F @ P_filt[k - 1] @ F.T + Q_gate)
        else:
            Pp_gate = Pp

        r_effs = []
        for s in range(3):
            R_s = np.eye(3) * vs[s]
            y_s = zs[s] - H3 @ xp
            S_s = sym(H3 @ Pp_gate @ H3.T + R_s)
            m_s = float(np.sqrt(max(0.0, y_s @ np.linalg.solve(S_s, y_s))))
            if np.isfinite(huber_c) and m_s > huber_c:
                dw_counts[s] += 1
                r_effs.append(vs[s] * (m_s / huber_c))
            else:
                r_effs.append(vs[s])

        z_stack = np.concatenate(zs)
        R_stack = np.diag(np.repeat(r_effs, 3))
        xc, Pc, *_ = joseph_update(xp, Pp, z_stack, H_stack, R_stack)

        # Causal heading update from Huber-filtered displacement
        de = xc[0] - x_filt[k - 1, 0]
        dn = xc[1] - x_filt[k - 1, 1]
        if np.hypot(de, dn) > 0.1:
            heading_rad = float(np.arctan2(de, dn))

        if use_zupt or use_nhc_lat or use_nhc_vert:
            speed_h = float(np.hypot(xc[3], xc[4]))
            if use_zupt and speed_h < STOPPED_SPEED_THRESH:
                xc, Pc, *_ = joseph_update(xc, Pc, z_zupt, H_zupt, R_zupt)
                zupt_count += 1
            elif use_nhc_lat or use_nhc_vert:
                rows_h = []
                vars_r = []
                if use_nhc_lat:
                    row = np.zeros(6)
                    row[3] = np.cos(heading_rad)
                    row[4] = -np.sin(heading_rad)
                    rows_h.append(row)
                    vars_r.append(SIGMA_NHC_LAT ** 2)
                if use_nhc_vert:
                    row = np.zeros(6)
                    row[5] = 1.0
                    rows_h.append(row)
                    vars_r.append(SIGMA_NHC_VERT ** 2)
                H_nhc = np.vstack(rows_h)
                z_nhc = np.zeros(len(rows_h))
                R_nhc = np.diag(vars_r)
                xc, Pc, *_ = joseph_update(xc, Pc, z_nhc, H_nhc, R_nhc)
                nhc_count += 1

        x_filt[k] = xc
        P_filt[k] = Pc

    pos = _causal_fixed_lag_positions(x_filt, P_filt, x_pred, P_pred, F_mats, lag)
    denom = max(1, n - 1)
    return {
        "pos": (pos[:, 0], pos[:, 1], pos[:, 2]),
        "dw_rates": dw_counts / denom,
        "zupt_rate": zupt_count / denom,
        "nhc_rate": nhc_count / denom,
    }


def make_ablation_configs():
    """Returns ordered list of (label, kind, kwargs) for the clean ablation."""
    return [
        ("baseline_rts6", "single", dict(q_h=2.0, q_v=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("qv010_only_full", "single", dict(q_h=2.0, q_v=0.10, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("nhclat_zupt_qv010_full", "single", dict(q_h=2.0, q_v=0.10, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=-1)),
        ("huber_only_full", "multi", dict(q_h=2.0, q_v=2.0, huber_c=HUBER_C, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("huber_qv010_raw", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=None, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("huber_qv010_qgate2_lag3", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=3)),
        ("huber_qv010_qgate2_full", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("huber_nhcfull_qv010_raw", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=None, use_nhc_lat=True, use_nhc_vert=True, use_zupt=True, lag=-1)),
        ("combo_raw_full", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=None, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=-1)),
        ("combo_qgate2_lag0", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=0)),
        ("combo_qgate2_lag3", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=3)),
        ("combo_qgate2_full", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=-1)),
    ]


def eval_config_on_round(kind, kwargs, r, ramp=None):
    if kind == "single":
        ew, nw, uw = r["z_w"]
        u_in = uw + ramp if ramp is not None else uw
        res = run_single_stream_filter(ew, nw, u_in, r["rv6"], r["dt"], **kwargs)
        ref = r["ref_w"]
    else:
        zl5 = r["z_l5"].copy()
        zb2b = r["z_b2b"].copy()
        zspp = r["z_spp"].copy()
        if ramp is not None:
            zl5[:, 2] += ramp
            zb2b[:, 2] += ramp
            zspp[:, 2] += ramp
        res = run_per_stream_combo(
            zl5, zb2b, zspp, r["var_l5"], r["var_b2b"], r["var_spp"], r["dt"], **kwargs
        )
        ref = r["ref_l"]
    return res, ref


def run_check_a_real_ablation(rounds):
    print("\n" + "=" * 96)
    print("CHECK (a): REAL NRTK CALIBRATION ROUNDS (n=842) — CLEAN ABLATION & BLOCK BOOTSTRAP")
    print("=" * 96)

    configs = make_ablation_configs()
    rows = []
    summary_rows = []
    pooled_errs = {}

    for label, kind, kwargs in configs:
        hs, vs = [], []
        t0 = time.perf_counter()
        n_tot = 0
        print(f"\n[{label}]")
        for r in rounds:
            res, ref = eval_config_on_round(kind, kwargs, r)
            se, sn, su = res["pos"]
            assert_finite(f"checkA:{label}:{r['name']}", se, sn, su)
            eh, ev = eval_errors_enu(se, sn, su, *ref, r["tlat"], r["tlon"], r["th"])
            hs.append(eh)
            vs.append(ev)
            n_tot += r["n"]
            dw = res["dw_rates"]
            rows.append({
                "variant": label,
                "round": r["name"],
                "h_rmse": rmse_metric(eh),
                "v_rmse": rmse_metric(ev),
                "rmse_3d": rmse_metric(np.hypot(eh, ev)),
                "dw_l5_pct": 100.0 * dw[0],
                "dw_b2b_pct": 100.0 * dw[1],
                "dw_spp_pct": 100.0 * dw[2],
                "zupt_pct": 100.0 * res["zupt_rate"],
                "nhc_pct": 100.0 * res["nhc_rate"],
            })
            print(
                f"  {r['name']}: H={rmse_metric(eh):.3f}m V={rmse_metric(ev):.3f}m "
                f"3D={rmse_metric(np.hypot(eh, ev)):.3f}m | "
                f"dw%={100*dw[0]:.1f}/{100*dw[1]:.1f}/{100*dw[2]:.1f} | "
                f"ZUPT={100*res['zupt_rate']:.1f}% NHC={100*res['nhc_rate']:.1f}%"
            )

        ms_per_ep = 1000.0 * (time.perf_counter() - t0) / n_tot
        ha, va = np.concatenate(hs), np.concatenate(vs)
        pooled_errs[label] = (ha, va)
        h_rms = rmse_metric(ha)
        v_rms = rmse_metric(va)
        d3_rms = rmse_metric(np.hypot(ha, va))

        base_ha, base_va = pooled_errs["baseline_rts6"]
        bh, bv, b3 = boot_stats(base_ha, base_va, ha, va)

        print(f"  POOLED: H={h_rms:.3f}m V={v_rms:.3f}m 3D={d3_rms:.3f}m | {ms_per_ep:.3f} ms/epoch")
        if label != "baseline_rts6":
            print(f"    vs baseline_rts6 -> dH: {fmt_boot(bh)}")
            print(f"                     -> dV: {fmt_boot(bv)}")
            print(f"                     -> d3: {fmt_boot(b3)}")

        rows.append({
            "variant": label,
            "round": "POOLED",
            "h_rmse": h_rms,
            "v_rmse": v_rms,
            "rmse_3d": d3_rms,
            "ms_per_epoch": ms_per_ep,
            "h_ci": fmt_boot(bh),
            "v_ci": fmt_boot(bv),
            "d3_ci": fmt_boot(b3),
        })
        summary_rows.append({
            "variant": label,
            "h_rmse_m": h_rms,
            "v_rmse_m": v_rms,
            "rmse_3d_m": d3_rms,
            "dH_m": bh["observed_diff"],
            "dH_ci": f"[{bh['ci_lower']:+.3f}, {bh['ci_upper']:+.3f}]",
            "dH_verdict": verdict_str(bh),
            "dV_m": bv["observed_diff"],
            "dV_ci": f"[{bv['ci_lower']:+.3f}, {bv['ci_upper']:+.3f}]",
            "dV_verdict": verdict_str(bv),
            "d3D_m": b3["observed_diff"],
            "d3D_ci": f"[{b3['ci_lower']:+.3f}, {b3['ci_upper']:+.3f}]",
            "d3D_verdict": verdict_str(b3),
            "ms_per_epoch": ms_per_ep,
        })

    # Incremental significance checks
    print("\n  [Incremental Head-to-Head Bootstrap Checks]")
    for a_name, b_name in [
        ("huber_only_full", "huber_qv010_qgate2_full"),
        ("huber_only_full", "combo_qgate2_full"),
        ("huber_qv010_qgate2_full", "combo_qgate2_full"),
        ("nhclat_zupt_qv010_full", "combo_qgate2_full"),
        ("huber_qv010_qgate2_full", "huber_qv010_qgate2_lag3"),
        ("combo_qgate2_full", "combo_qgate2_lag3"),
    ]:
        ah, av = pooled_errs[a_name]
        bh_e, bv_e = pooled_errs[b_name]
        dh, dv, d3 = boot_stats(ah, av, bh_e, bv_e)
        print(f"    {b_name} vs {a_name}:")
        print(f"      dH: {fmt_boot(dh)}")
        print(f"      dV: {fmt_boot(dv)}")
        print(f"      d3: {fmt_boot(d3)}")

    # Lag curve specifically for huber_qv010_qgate2 (cleanest) AND combo_qgate2
    print("\n  [Final Combo Fixed-Lag RTS Curve (sim_c2.795 q_gate=2.0 + NHC_LAT + ZUPT + q_v=0.10)]")
    lag_rows = []
    lags = [0, 1, 2, 3, 5, 10, 20, -1]
    lag_pooled = {}
    for lag in lags:
        hs, vs = [], []
        t0 = time.perf_counter()
        n_tot = 0
        for r in rounds:
            res = run_per_stream_combo(
                r["z_l5"], r["z_b2b"], r["z_spp"],
                r["var_l5"], r["var_b2b"], r["var_spp"], r["dt"],
                q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0,
                use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=lag,
            )
            eh, ev = eval_errors_enu(*res["pos"], *r["ref_l"], r["tlat"], r["tlon"], r["th"])
            hs.append(eh)
            vs.append(ev)
            n_tot += r["n"]
        ms_ep = 1000.0 * (time.perf_counter() - t0) / n_tot
        ha, va = np.concatenate(hs), np.concatenate(vs)
        lag_pooled[lag] = (rmse_metric(ha), rmse_metric(va), rmse_metric(np.hypot(ha, va)), ms_ep)

    h0, v0, _, _ = lag_pooled[0]
    hf, vf, _, _ = lag_pooled[-1]
    print(f"    {'Lag':>6s} | {'H RMSE':>7s} | {'%H Gain':>7s} | {'V RMSE':>7s} | {'%V Gain':>7s} | {'3D RMSE':>7s} | {'ms/epoch':>8s}")
    print("    " + "-" * 68)
    for lag in lags:
        h, v, d3, ms = lag_pooled[lag]
        pct_h = 100.0 * (h0 - h) / (h0 - hf) if abs(h0 - hf) > 1e-9 else 0.0
        pct_v = 100.0 * (v0 - v) / (v0 - vf) if abs(v0 - vf) > 1e-9 else 0.0
        lab = "full" if lag < 0 else f"{lag}s"
        print(f"    {lab:>6s} | {h:6.3f}m | {pct_h:6.1f}% | {v:6.3f}m | {pct_v:6.1f}% | {d3:6.3f}m | {ms:8.3f}")
        lag_rows.append({
            "lag_s": "full" if lag < 0 else lag,
            "h_rmse_m": h, "pct_h_gain": pct_h,
            "v_rmse_m": v, "pct_v_gain": pct_v,
            "rmse_3d_m": d3, "ms_per_epoch": ms,
        })

    pd.DataFrame(rows).to_csv(OUT_DIR / "ablation_per_round.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "ablation_summary.csv", index=False)
    pd.DataFrame(lag_rows).to_csv(OUT_DIR / "combo_lag_curve.csv", index=False)
    return summary_rows


def run_check_b_synthetic_flyover(rounds):
    print("\n" + "=" * 96)
    print("CHECK (b): SYNTHETIC +6 m / 20 s COSINE FLYOVER RAMP CHECK (30-epoch ramp window)")
    print("=" * 96)

    flyover_configs = [
        ("baseline_rts6", "single", dict(q_h=2.0, q_v=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("qv010_only_full", "single", dict(q_h=2.0, q_v=0.10, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("nhclat_zupt_qv010_full", "single", dict(q_h=2.0, q_v=0.10, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=-1)),
        ("huber_qv010_raw", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=None, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("huber_qv010_qgate2_full", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
        ("huber_qv010_qgate2_lag3", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=3)),
        ("huber_nhcfull_qv010_raw (WITH NHC_VERT)", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=None, use_nhc_lat=True, use_nhc_vert=True, use_zupt=True, lag=-1)),
        ("combo_qgate2_full (NO NHC_VERT)", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=-1)),
        ("combo_qgate2_lag3 (NO NHC_VERT)", "multi", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=3)),
    ]

    rows = []
    header = f"  {'Variant':42s} | {'R1 V':>7s} | {'R2 V':>7s} | {'R3 V':>7s} | {'Pooled V':>8s} | {'Max Lag':>7s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for label, kind, kwargs in flyover_configs:
        ev_rounds = []
        max_lags = []
        for r in rounds:
            m = r["n"]
            s0 = m // 3
            ramp = np.zeros(m)
            ramp[s0:s0 + 20] = 3.0 * (1.0 - np.cos(np.pi * np.arange(20) / 19.0))
            ramp[s0 + 20:] = 6.0
            sl = slice(s0, s0 + 30)

            res, ref = eval_config_on_round(kind, kwargs, r, ramp=ramp)
            se, sn, su = res["pos"]
            assert_finite(f"checkB:{label}:{r['name']}", se, sn, su)
            _, _, h_est = local_enu_to_latlon(se, sn, su, *ref)
            h_true_ramp = r["th"] + ramp
            err_signed = h_est[sl] - h_true_ramp[sl]
            ev = np.abs(err_signed)
            ev_rounds.append(ev)
            max_lags.append(float(np.max(np.abs(err_signed))))

            rows.append({
                "variant": label,
                "round": r["name"],
                "ramp_v_rmse_m": rmse_metric(ev),
                "ramp_max_abs_m": float(np.max(ev)),
                "dw_l5_pct": 100.0 * res["dw_rates"][0],
                "dw_b2b_pct": 100.0 * res["dw_rates"][1],
            })

        pooled_v = rmse_metric(np.concatenate(ev_rounds))
        rows.append({
            "variant": label,
            "round": "POOLED",
            "ramp_v_rmse_m": pooled_v,
            "ramp_max_abs_m": float(np.max(max_lags)),
        })
        print(
            f"  {label:42s} | {rmse_metric(ev_rounds[0]):6.3f}m | {rmse_metric(ev_rounds[1]):6.3f}m | "
            f"{rmse_metric(ev_rounds[2]):6.3f}m | {pooled_v:7.3f}m | {max(max_lags):6.3f}m"
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "flyover_check.csv", index=False)


def run_check_c_10km_stability(drives):
    print("\n" + "=" * 96)
    print("CHECK (c): 10 KM BLIND FIELD STABILITY (Truth-Free Divergence vs 6-State RTS)")
    print("=" * 96)

    rows = []
    for d in drives:
        se6, sn6, su6, *_ = rts_smooth_track(*d["z_w"], d["rv6"], d["dt"], accel_noise_std=2.0)["rts"]
        lat6, lon6, h6 = local_enu_to_latlon(se6, sn6, su6, *d["ref_w"])

        combo_outputs = {}
        variants_10km = [
            ("huber_qv010_qgate2_lag3", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=3)),
            ("huber_qv010_qgate2_full", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=False, use_nhc_vert=False, use_zupt=False, lag=-1)),
            ("combo_qgate2_lag3", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=3)),
            ("combo_qgate2_full", dict(q_h=2.0, q_v=0.10, huber_c=HUBER_C, q_v_gate=2.0, use_nhc_lat=True, use_nhc_vert=False, use_zupt=True, lag=-1)),
        ]
        for label, kw in variants_10km:
            t0 = time.perf_counter()
            res = run_per_stream_combo(
                d["z_l5"], d["z_b2b"], d["z_spp"],
                d["var_l5"], d["var_b2b"], d["var_spp"], d["dt"],
                **kw,
            )
            ms_ep = 1000.0 * (time.perf_counter() - t0) / d["n"]
            se, sn, su = res["pos"]
            assert_finite(f"checkC:{label}:{d['name']}", se, sn, su)
            lat, lon, h = local_enu_to_latlon(se, sn, su, *d["ref_l"])
            combo_outputs[label] = (lat, lon, h)

            dh = np.array([horizontal_distance_m(lat[i], lon[i], lat6[i], lon6[i]) for i in range(d["n"])])
            dv = np.abs(h - h6)
            dw = res["dw_rates"]
            rows.append({
                "drive": d["name"],
                "n_epochs": d["n"],
                "variant": label,
                "h_diff_rms_m": rmse_metric(dh),
                "h_diff_max_m": float(dh.max()),
                "v_diff_rms_m": rmse_metric(dv),
                "v_diff_max_m": float(dv.max()),
                "dw_l5_pct": 100.0 * dw[0],
                "dw_b2b_pct": 100.0 * dw[1],
                "dw_spp_pct": 100.0 * dw[2],
                "zupt_pct": 100.0 * res["zupt_rate"],
                "nhc_pct": 100.0 * res["nhc_rate"],
                "ms_per_epoch": ms_ep,
            })
            print(
                f"  {d['name']} (n={d['n']}) {label:10s}: "
                f"H diff RMS={rmse_metric(dh):.3f}m max={dh.max():.3f}m | "
                f"V diff RMS={rmse_metric(dv):.3f}m max={dv.max():.3f}m | "
                f"dw%={100*dw[0]:.1f}/{100*dw[1]:.1f}/{100*dw[2]:.1f} | "
                f"ZUPT={100*res['zupt_rate']:.1f}% | {ms_ep:.3f} ms/ep"
            )

        # Also compare lag3 vs full directly
        for a_k, b_k in [("huber_qv010_qgate2_lag3", "huber_qv010_qgate2_full"), ("combo_qgate2_lag3", "combo_qgate2_full")]:
            lat3, lon3, h3 = combo_outputs[a_k]
            latf, lonf, hf = combo_outputs[b_k]
            dh3f = np.array([horizontal_distance_m(lat3[i], lon3[i], latf[i], lonf[i]) for i in range(d["n"])])
            dv3f = np.abs(h3 - hf)
            print(
                f"    -> {d['name']} {a_k} vs {b_k}: "
                f"H diff RMS={rmse_metric(dh3f):.4f}m max={dh3f.max():.4f}m | "
                f"V diff RMS={rmse_metric(dv3f):.4f}m max={dv3f.max():.4f}m"
            )

    pd.DataFrame(rows).to_csv(OUT_DIR / "stability_10km.csv", index=False)


def main():
    rounds = load_benchmark_rounds()
    drives = load_10km_drives()
    print(f"Loaded {len(rounds)} calibration rounds (n={sum(r['n'] for r in rounds)}) and {len(drives)} 10 KM drives.")

    summary_rows = run_check_a_real_ablation(rounds)
    run_check_b_synthetic_flyover(rounds)
    run_check_c_10km_stability(drives)

    print("\n" + "=" * 96)
    print("FINAL MASTER ABLATION TABLE (n=842 pooled, 15-epoch block bootstrap vs baseline_rts6)")
    print("=" * 96)
    df_sum = pd.DataFrame(summary_rows)
    cols = ["variant", "h_rmse_m", "v_rmse_m", "rmse_3d_m", "dH_m", "dH_verdict", "dV_m", "dV_verdict", "d3D_m", "d3D_verdict", "ms_per_epoch"]
    print(df_sum[cols].round(3).to_string(index=False))
    print(f"\nAll CSV outputs saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
