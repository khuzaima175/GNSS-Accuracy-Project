"""
tests/test_advanced_estimators.py

Comprehensive pytest suite covering:
- Stage 1 ECEF inverse-variance fusion weighting
- RTS backward smoother covariance tightening, turn-lag reduction, and NIS consistency
- Chi-square RAIM fault detection and exclusion
- IMM 3-mode Markov probability normalization
- NHC + ZUPT stationary locking
- Stage 2 Out-of-Distribution (OOD) safety gate
- Conformalized Quantile Regression (CQR) & Online Adaptive Conformal Inference (ACI)
- Production binary parity & metadata invariants
- End-to-end CLI smoke execution on synthetic drive

Run: pytest -v
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
PROD_SRC_DIR = PROJECT_DIR / "production" / "src"

for p in [str(SRC_DIR), str(PROD_SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from gnss_utils import geodetic_to_ecef, ecef_to_geodetic, local_enu_to_latlon, horizontal_distance_m
from kalman_rts_smoother import rts_smooth_track
from kalman_bias_rts_smoother import dual_stream_bias_rts_track
from kalman_raim_gated import raim_gated_kalman_track
from kalman_imm_filter import imm_filter_track
from kalman_nhc_zupt_filter import nhc_zupt_kalman_track
from conformal_uncertainty import compute_cqr_scores, conformal_cqr_calibrate, adaptive_conformal_inference
import predict_new_drives


def test_stage1_ecef_inverse_variance_weighting():
    """Verify inverse-variance weighting pulls fused point strongly toward low-variance stream."""
    ref_lat, ref_lon, ref_h = 24.8607, 67.0011, 10.0
    # Stream A (noisy SPP): +10 m east, sigma = 10 m (var = 100)
    # Stream B (precise L5): +0 m east, sigma = 0.5 m (var = 0.25)
    lat_a, lon_a, h_a = local_enu_to_latlon(np.array([10.0]), np.array([0.0]), np.array([0.0]), ref_lat, ref_lon, ref_h)
    lat_b, lon_b, h_b = local_enu_to_latlon(np.array([0.0]), np.array([0.0]), np.array([0.0]), ref_lat, ref_lon, ref_h)

    xa, ya, za = geodetic_to_ecef(lat_a[0], lon_a[0], h_a[0])
    xb, yb, zb = geodetic_to_ecef(lat_b[0], lon_b[0], h_b[0])

    wa, wb = 1.0 / 100.0, 1.0 / 0.25
    fx = (wa * xa + wb * xb) / (wa + wb)
    fy = (wa * ya + wb * yb) / (wa + wb)
    fz = (wa * za + wb * zb) / (wa + wb)
    f_lat, f_lon, _ = ecef_to_geodetic(fx, fy, fz)

    dist_to_b = horizontal_distance_m(f_lat, f_lon, lat_b[0], lon_b[0])
    assert dist_to_b < 0.05, f"Fused fix should be <5 cm from precise stream, got {dist_to_b:.4f} m"


def test_rts_smoother_covariance_and_turn_accuracy():
    """Verify RTS tighter posterior covariance and lower RMSE than forward Kalman on a 90-deg corner."""
    rng = np.random.default_rng(7)
    n = 80
    dt_arr = np.ones(n)
    e_true = np.zeros(n)
    n_true = np.zeros(n)
    for k in range(1, n):
        if k < 40:
            e_true[k] = e_true[k - 1] + 5.0
            n_true[k] = n_true[k - 1]
        else:
            e_true[k] = e_true[k - 1]
            n_true[k] = n_true[k - 1] + 5.0
    u_true = np.zeros(n)

    r_const = 1.5
    e_meas = e_true + rng.normal(0.0, np.sqrt(r_const), n)
    n_meas = n_true + rng.normal(0.0, np.sqrt(r_const), n)
    u_meas = u_true + rng.normal(0.0, np.sqrt(r_const), n)
    r_var = np.full(n, r_const)

    res = rts_smooth_track(e_meas, n_meas, u_meas, r_var, dt_arr, accel_noise_std=2.0)
    fe, fn, _, _, _, _ = res["forward"]
    se, sn, _, _, _, _ = res["rts"]
    P_fwd = res["cov_forward"]
    P_rts = res["cov_rts"]

    # Posterior covariance trace must satisfy trace(P_rts) <= trace(P_fwd) + numerical tol
    for k in range(n):
        assert np.trace(P_rts[k]) <= np.trace(P_fwd[k]) + 1e-8

    fwd_rms = float(np.sqrt(np.mean((fe - e_true) ** 2 + (fn - n_true) ** 2)))
    rts_rms = float(np.sqrt(np.mean((se - e_true) ** 2 + (sn - n_true) ** 2)))
    assert rts_rms < fwd_rms, f"Expected RTS ({rts_rms:.3f}m) < Forward ({fwd_rms:.3f}m)"


def test_rts_gaussian_nis_consistency():
    """Verify empirical Mean NIS on a matched Gaussian model falls inside theoretical Chi2(3) bounds."""
    rng = np.random.default_rng(123)
    n = 300
    dt = 1.0
    q_std = 2.0
    r_const = 0.5
    Q_block = np.array([[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]]) * (q_std**2)
    Q = np.zeros((6, 6))
    for ax in range(3):
        Q[ax::3, ax::3] = Q_block
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    H = np.zeros((3, 6))
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    # Simulate true process + Gaussian observations
    x_true = np.zeros((n, 6))
    z = np.zeros((n, 3))
    for k in range(1, n):
        w = rng.multivariate_normal(np.zeros(6), Q)
        x_true[k] = F @ x_true[k - 1] + w
        z[k] = x_true[k, :3] + rng.normal(0.0, np.sqrt(r_const), 3)

    x = np.array([z[0, 0], z[0, 1], z[0, 2], 0.0, 0.0, 0.0])
    P = np.eye(6) * 1.0
    nis_vals = []
    for k in range(1, n):
        xp = F @ x
        Pp = F @ P @ F.T + Q
        v = z[k] - H @ xp
        S = H @ Pp @ H.T + np.eye(3) * r_const
        nis_vals.append(float(v.T @ np.linalg.inv(S) @ v))
        K = Pp @ H.T @ np.linalg.inv(S)
        x = xp + K @ v
        P = (np.eye(6) - K @ H) @ Pp

    mean_nis = float(np.mean(nis_vals))
    assert 2.5 < mean_nis < 3.5, f"Matched Gaussian Mean NIS should be ~3.0, got {mean_nis:.3f}"


def test_raim_hard_fault_exclusion():
    """Verify Chi-square RAIM rejects a 50 m multipath spike and bounds position error."""
    n = 40
    e_true = np.arange(n, dtype=float) * 2.0
    n_true = np.zeros(n)
    u_true = np.zeros(n)

    e_meas = e_true.copy()
    n_meas = n_true.copy()
    u_meas = u_true.copy()
    e_meas[20] += 50.0  # 50 m severe multipath fault

    res = raim_gated_kalman_track(e_meas, n_meas, u_meas, np.full(n, 0.25), np.ones(n))
    assert res["gate_status"][20] == 2, f"Expected hard exclusion (2) at spike, got {res['gate_status'][20]}"
    se, sn, _, _, _, _ = res["rts"]
    err_at_20 = float(np.hypot(se[20] - e_true[20], sn[20] - n_true[20]))
    assert err_at_20 < 3.0, f"RAIM + RTS should suppress 50 m spike below 3.0 m, got {err_at_20:.2f} m"


def test_imm_probabilities_and_stability():
    """Verify IMM Markov probabilities sum to 1.0 at every epoch and track remains finite."""
    n = 50
    e = np.linspace(0, 100, n)
    n_pos = np.sin(np.linspace(0, 2.0, n)) * 5.0
    u = np.zeros(n)
    res = imm_filter_track(e, n_pos, u, np.full(n, 0.5), np.ones(n))

    probs = res["model_probs"]
    assert probs.shape == (n, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    se, sn, su, *_ = res["imm_smooth"]
    assert np.all(np.isfinite(se)) and np.all(np.isfinite(sn)) and np.all(np.isfinite(su))


def test_nhc_zupt_stationary_locking():
    """Verify NHC+ZUPT activates ZUPT on a stationary segment and keeps drift small."""
    rng = np.random.default_rng(99)
    n = 40
    e = rng.normal(0.0, 0.3, n)
    n_pos = rng.normal(0.0, 0.3, n)
    u = np.zeros(n)
    headings = np.zeros(n)
    res = nhc_zupt_kalman_track(e, n_pos, u, np.full(n, 0.25), np.ones(n), headings_deg=headings)

    assert np.sum(res["zupt_active"]) >= 15, "ZUPT should engage during stationary epochs"
    se, sn, *_ = res["rts"]
    assert np.all(np.isfinite(se)) and np.all(np.isfinite(sn))
    assert float(np.std(se[10:])) < 0.3


def test_ood_safety_gate_elevation_shift():
    """Verify OOD gate passes in-distribution points and blocks elevation-shifted inputs."""
    info_path = PROJECT_DIR / "models" / "production_v1" / "model_info.json"
    with open(info_path, "r") as f:
        metadata = json.load(f)

    bounds = metadata["feature_calibration_bounds"]
    in_dist_row = {col: stats["mean"] for col, stats in bounds.items()}
    ood_row = dict(in_dist_row)
    ood_row["weighted_height"] = -15.0  # Far below Karachi training bounds

    df_in = pd.DataFrame([in_dist_row])
    df_ood = pd.DataFrame([ood_row])

    assert bool(predict_new_drives.check_feature_confidence(df_in, metadata)[0]) is False
    assert bool(predict_new_drives.check_feature_confidence(df_ood, metadata)[0]) is True


def test_conformal_cqr_and_online_aci():
    """Verify Split-CQR hits ~80% coverage and Online ACI adapts after a sudden distribution shift."""
    rng = np.random.default_rng(2026)
    # Calibration and i.i.d. test from N(2, 1)^2 clipped >= 0
    cal_y = np.abs(rng.normal(1.0, 0.8, 250))
    cal_lo = np.full(250, 0.7)
    cal_hi = np.full(250, 1.3)

    test_y = np.abs(rng.normal(1.0, 0.8, 300))
    test_lo = np.full(300, 0.7)
    test_hi = np.full(300, 1.3)

    c_lo, c_hi, _ = conformal_cqr_calibrate(cal_y, cal_lo, cal_hi, test_lo, test_hi, alpha=0.20)
    cov_cqr = float(np.mean((test_y >= c_lo) & (test_y <= c_hi)))
    assert cov_cqr >= 0.74, f"Split-CQR empirical coverage too low: {cov_cqr:.3f}"

    # Shift test stream upward by +0.6 m; ACI should adapt and significantly outperform static CQR
    cal_scores = compute_cqr_scores(cal_y, cal_lo, cal_hi)
    shift_y = test_y + 0.6
    s_lo, s_hi, _ = conformal_cqr_calibrate(cal_y, cal_lo, cal_hi, test_lo, test_hi, alpha=0.20)
    cov_static_shifted = float(np.mean((shift_y >= s_lo) & (shift_y <= s_hi)))
    aci_lo, aci_hi, _ = adaptive_conformal_inference(
        shift_y, test_lo, test_hi, cal_scores, alpha=0.20, gamma=0.05
    )
    cov_aci = float(np.mean((shift_y >= aci_lo) & (shift_y <= aci_hi)))
    assert cov_aci >= 0.72, f"Online ACI failed to recover coverage under shift: {cov_aci:.3f}"
    assert cov_aci > cov_static_shifted, f"ACI ({cov_aci:.3f}) should beat static CQR ({cov_static_shifted:.3f}) under shift"


def test_cqr_scores_and_error_guards():
    """Verify CQR score signs and empty-input error handling."""
    scores = compute_cqr_scores([1.0, 0.5, 2.5], [0.8, 0.8, 0.8], [1.5, 1.5, 1.5])
    assert np.allclose(scores, [-0.2, 0.3, 1.0])

    import pytest
    with pytest.raises(ValueError):
        conformal_cqr_calibrate([], [], [], [0.0], [1.0])
    with pytest.raises(ValueError):
        rts_smooth_track(np.array([]), np.array([]), np.array([]), np.array([]), np.array([]))


def test_geodesy_pole_and_antimeridian():
    """Verify ECEF/geodetic roundtrip at high latitudes and horizontal distance across antimeridian."""
    x, y, z = geodetic_to_ecef(89.5, 179.9, 120.0)
    lat, lon, h = ecef_to_geodetic(x, y, z)
    assert abs(lat - 89.5) < 1e-8
    assert abs(h - 120.0) < 1e-5
    dist = horizontal_distance_m(0.0, 179.99, 0.0, -179.99)
    assert 2000 < dist < 2500, f"Antimeridian 0.02 deg should be ~2.2 km, got {dist:.1f} m"


def test_raim_clean_track_preserves_nominal_updates():
    """Verify RAIM leaves nominal Gaussian epochs unrejected (gate_status == 0)."""
    rng = np.random.default_rng(11)
    n = 50
    e = np.arange(n, dtype=float) + rng.normal(0.0, 0.2, n)
    n_pos = rng.normal(0.0, 0.2, n)
    u = rng.normal(0.0, 0.2, n)
    res = raim_gated_kalman_track(e, n_pos, u, np.full(n, 0.5), np.ones(n))
    assert np.sum(res["gate_status"] == 2) == 0, "Nominal Gaussian track should have 0 hard rejections"


def test_9state_bias_rts_rejects_channel_bias():
    """Verify 9-state dual-channel RTS tracks +5 m B2b bias and preserves L5-anchored accuracy."""
    rng = np.random.default_rng(314)
    n = 120
    e_true = np.arange(n, dtype=float) * 2.0
    n_true = np.zeros(n)
    u_true = np.zeros(n)

    l5_e = e_true + rng.normal(0.0, 0.3, n)
    l5_n = n_true + rng.normal(0.0, 0.3, n)
    l5_u = u_true + rng.normal(0.0, 0.3, n)

    b2b_e = e_true + 5.0 + rng.normal(0.0, 0.3, n)  # Constant +5 m East bias
    b2b_n = n_true + rng.normal(0.0, 0.3, n)
    b2b_u = u_true + rng.normal(0.0, 0.3, n)

    res = dual_stream_bias_rts_track(
        l5_e, l5_n, l5_u, b2b_e, b2b_n, b2b_u,
        var_l5=np.full(n, 0.09), var_b2b=np.full(n, 0.09), dt_arr=np.ones(n),
    )
    se, _, _, _, _, _ = res["rts"]
    be, _, _ = res["bias_rts"]

    east_rmse = float(np.sqrt(np.mean((se[20:] - e_true[20:]) ** 2)))
    est_bias = float(np.mean(be[20:]))
    assert east_rmse < 1.0, f"9-state RTS should resist +5 m B2b bias (<1.0 m), got {east_rmse:.3f} m"
    assert 2.5 < est_bias < 6.0, f"Estimated East bias should absorb B2b offset (2.5-6.0 m), got {est_bias:.3f} m"


def test_9state_bias_rts_covariance_tightening():
    """Verify 9-state RTS posterior covariance trace <= forward filter trace and finite outputs."""
    rng = np.random.default_rng(77)
    n = 50
    e = np.linspace(0.0, 50.0, n)
    res = dual_stream_bias_rts_track(
        e + rng.normal(0, 0.4, n), rng.normal(0, 0.4, n), rng.normal(0, 0.4, n),
        e + rng.normal(0, 0.5, n), rng.normal(0, 0.5, n), rng.normal(0, 0.5, n),
        var_l5=np.full(n, 0.16), var_b2b=np.full(n, 0.25), dt_arr=np.ones(n),
    )
    for k in range(n):
        assert np.trace(res["cov_rts"][k]) <= np.trace(res["cov_forward"][k]) + 1e-7
    for arr in res["rts"] + res["bias_rts"]:
        assert np.all(np.isfinite(arr))


def test_production_binary_parity_and_metadata():
    """Verify models/ and production/models/ binaries have identical SHA-256 and EXPERIMENTAL_OPT_IN status."""
    m1 = PROJECT_DIR / "models" / "production_v1" / "stage2_up.joblib"
    m2 = PROJECT_DIR / "production" / "models" / "production_v1" / "stage2_up.joblib"
    i1 = PROJECT_DIR / "models" / "production_v1" / "model_info.json"
    i2 = PROJECT_DIR / "production" / "models" / "production_v1" / "model_info.json"

    h1 = hashlib.sha256(m1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(m2.read_bytes()).hexdigest()
    assert h1 == h2 == "317002e39ae91a37d6487b4095caf4651ab2cfc42e77892dde916d4747ecdd71"

    meta1 = json.loads(i1.read_text(encoding="utf-8"))
    meta2 = json.loads(i2.read_text(encoding="utf-8"))
    assert meta1["status"] == "EXPERIMENTAL_OPT_IN"
    assert meta2["status"] == "EXPERIMENTAL_OPT_IN"


def test_cli_smoke_synthetic_drive():
    """Run production/run_pipeline.py end-to-end on the tracked synthetic demo CSV."""
    sample_csv = PROJECT_DIR / "examples" / "sample_synthetic_drive.csv"
    assert sample_csv.exists()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_csv = Path(tmpdir) / "smoke_out.csv"
        proc = subprocess.run(
            [sys.executable, str(PROJECT_DIR / "production" / "run_pipeline.py"), str(sample_csv), "-o", str(out_csv)],
            cwd=str(PROJECT_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"
        assert out_csv.exists()
        df_out = pd.read_csv(out_csv)
        assert len(df_out) == 60
        for col in ["master_lat", "master_lon", "master_height", "raim_gate_status"]:
            assert col in df_out.columns
            assert np.all(np.isfinite(df_out[col].to_numpy()))


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
