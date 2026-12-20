"""
experiment_v2_loose_ends.py

Pre-registered test of three "v2.0 loose end" ideas on the 3 NRTK ground-truth
rounds (the 10 KM drives have no truth and are NOT used).

PROTOCOL (fixed before any result was seen)
-------------------------------------------
Common base: 6-state constant-velocity Kalman + RTS smoother, identical to
src/kalman_rts_smoother.py (q = 2.0 m/s^2, R = inverse-variance B2b/L5 combined).
Errors are computed in local ENU against NRTK truth. Uncertainty on every
pooled RMS difference = moving-block bootstrap (block 20 epochs, 2000 resamples,
blocks resampled within each round), 95% percentile CI. A change "helps" only if
the whole CI is below zero.

EXP A - Vertical process noise (Q_up)
  Grid q_v in {0.05, 0.1, 0.2, 0.5, 1.0, 2.0} m/s^2, horizontal q fixed at 2.0.
  Selection: leave-one-round-out (pick q_v minimizing vertical RMS on the other
  two rounds, report on the held-out round). Primary metric: held-out vertical RMS.
  Note: Q and R are axis-decoupled, so horizontal output is mathematically
  unchanged; this is verified numerically, not assumed.

EXP B - Two-pass RAIM before RTS
  Pass 1: plain RTS. Each fix is scored against the smoothed track:
    d_k = r_k^T (R_k - P_s,k)^-1 r_k   (smoothed-residual chi^2, 3 dof,
    eigenvalues floored at 0.1*R_k).
  Pass 2: RTS again with the existing project tiers: d > 16.266 -> fix skipped,
  7.815 < d <= 16.266 -> R inflated by d/7.815.
  Compared against plain RTS and the existing single-pass RAIM-gated RTS.
  Metrics: overall H/V RMS, plus RMS on "spike neighbours" = epochs within +/-5
  of a pass-1 hard flag (truth-free definition), excluding the flagged epochs.

EXP C - Tunnel-exit probation window
  Rule: for the first 5 fixes after a gap > 5 s, R is multiplied by 10.
  C1 (real exits): the rounds contain 6 real logging gaps (19-47 s). Exit window =
     first 10 epochs after each gap. Also reports whether raw exit fixes are
     actually worse than normal fixes (is there "exit garbage" at all?).
  C2 (synthetic clean outages): 30 s blackouts starting every 40 epochs; exit fixes
     left untouched -> measures the COST of probation on clean exits.
  C3 (synthetic dirty exits, clearly labelled synthetic): same outages, the first
     5 exit fixes get injected offsets of [6,4,3,2,1] m (random horizontal
     direction, same-magnitude random-sign vertical, seed 42) -> upper-bound BENEFIT.
  Reported for both forward (real-time) and RTS (post-processed).
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnss_utils import latlon_to_local_enu  # noqa: E402

ROUNDS = [
    ("Round 1", "data/processed/Round1 1026-1035/round1_baseline_error.csv"),
    ("Round 2", "data/processed/Round2 1049-1057/round2_baseline_error.csv"),
    ("Round 3", "data/processed/Round3 1105-1111/round3_baseline_error.csv"),
]
OUT_DIR = "results/v2_loose_ends"

Q_H = 2.0
QV_GRID = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
CHI2_SOFT, CHI2_HARD = 7.815, 16.266
GAP_S = 5.0
PROB_N, PROB_FACTOR = 5, 10.0
EXIT_WIN = 10
BLOCK, N_BOOT = 20, 2000


# ---------------------------------------------------------------------------
# Core filter
# ---------------------------------------------------------------------------
def kf_rts(z, r_var, dt_arr, q_h=Q_H, q_v=Q_H, r_scale=None, skip=None, raim=False):
    """Forward CV Kalman + RTS. z: (n,3) ENU fixes. Returns dict of arrays."""
    n = len(z)
    r_scale = np.ones(n) if r_scale is None else r_scale
    skip = np.zeros(n, bool) if skip is None else skip
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    qs = np.array([q_h, q_h, q_v]) ** 2

    xf = np.zeros((n, 6)); Pf = np.zeros((n, 6, 6))
    xp = np.zeros((n, 6)); Pp = np.zeros((n, 6, 6)); Fs = np.zeros((n, 6, 6))
    xf[0] = np.r_[z[0], 0, 0, 0]; Pf[0] = np.eye(6) * 10.0
    xp[0], Pp[0], Fs[0] = xf[0], Pf[0], np.eye(6)

    for k in range(1, n):
        dt = dt_arr[k] if np.isfinite(dt_arr[k]) and dt_arr[k] > 0 else 1.0
        F = np.eye(6); F[0, 3] = F[1, 4] = F[2, 5] = dt
        Q = np.zeros((6, 6))
        for a in range(3):
            Q[a, a] = dt**4 / 4 * qs[a]
            Q[a, a + 3] = Q[a + 3, a] = dt**3 / 2 * qs[a]
            Q[a + 3, a + 3] = dt**2 * qs[a]
        Fs[k] = F
        xp[k] = F @ xf[k - 1]
        Pp[k] = F @ Pf[k - 1] @ F.T + Q
        if skip[k]:
            xf[k], Pf[k] = xp[k], Pp[k]
            continue
        R = np.eye(3) * max(r_var[k], 1e-6) * r_scale[k]
        y = z[k] - H @ xp[k]
        S = H @ Pp[k] @ H.T + R
        if raim:
            g = float(y @ np.linalg.solve(S, y))
            if g > CHI2_HARD:
                xf[k], Pf[k] = xp[k], Pp[k]
                continue
            if g > CHI2_SOFT:
                R = R * (g / CHI2_SOFT)
                S = H @ Pp[k] @ H.T + R
        K = Pp[k] @ H.T @ np.linalg.inv(S)
        xf[k] = xp[k] + K @ y
        Pf[k] = (np.eye(6) - K @ H) @ Pp[k]

    xs = np.zeros_like(xf); Ps = np.zeros_like(Pf)
    xs[-1], Ps[-1] = xf[-1], Pf[-1]
    for k in range(n - 2, -1, -1):
        C = Pf[k] @ Fs[k + 1].T @ np.linalg.pinv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return {"fwd": xf[:, :3], "rts": xs[:, :3], "Ps": Ps}


def smoothed_residual_chi2(z, r_var, res):
    """d_k = r^T (R - P_s)^-1 r with eigenvalue floor 0.1*R."""
    n = len(z)
    d = np.zeros(n)
    for k in range(n):
        r = z[k] - res["rts"][k]
        Rk = max(r_var[k], 1e-6)
        M = np.eye(3) * Rk - res["Ps"][k, :3, :3]
        w, V = np.linalg.eigh((M + M.T) / 2)
        w = np.maximum(w, 0.1 * Rk)
        d[k] = float(r @ (V @ np.diag(1 / w) @ V.T) @ r)
    return d


def two_pass(z, r_var, dt):
    res1 = kf_rts(z, r_var, dt)
    d = smoothed_residual_chi2(z, r_var, res1)
    skip = d > CHI2_HARD
    scale = np.where((d > CHI2_SOFT) & ~skip, d / CHI2_SOFT, 1.0)
    skip[0] = False
    return kf_rts(z, r_var, dt, r_scale=scale, skip=skip), d


# ---------------------------------------------------------------------------
# Data + metrics
# ---------------------------------------------------------------------------
def load_round(path):
    df = pd.read_csv(path, parse_dates=["timestamp_utc"]).sort_values("timestamp_utc").reset_index(drop=True)
    lat0, lon0, h0 = df.weighted_lat.iloc[0], df.weighted_lon.iloc[0], df.weighted_height.iloc[0]
    z = np.column_stack(latlon_to_local_enu(df.weighted_lat.to_numpy(), df.weighted_lon.to_numpy(),
                                            df.weighted_height.to_numpy(), lat0, lon0, h0))
    t = np.column_stack(latlon_to_local_enu(df.truth_lat.to_numpy(), df.truth_lon.to_numpy(),
                                            df.truth_height.to_numpy(), lat0, lon0, h0))
    vb = (df.b2b_std_x**2 + df.b2b_std_y**2 + df.b2b_std_z**2) / 3
    vl = (df.l5_std_x**2 + df.l5_std_y**2 + df.l5_std_z**2) / 3
    r_var = (1 / (1 / vb.clip(lower=1e-6) + 1 / vl.clip(lower=1e-6))).to_numpy()
    dt = np.r_[1.0, df.timestamp_utc.diff().dt.total_seconds().to_numpy()[1:]]
    return z, t, r_var, dt


def herr(est, truth):
    return np.hypot(est[:, 0] - truth[:, 0], est[:, 1] - truth[:, 1])


def verr(est, truth):
    return np.abs(est[:, 2] - truth[:, 2])


def rms(a):
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a**2))) if len(a) else np.nan


def block_boot_diff(per_round_pairs, seed=0):
    """per_round_pairs: list of (err_candidate, err_baseline) arrays per round.
    Returns (point diff of pooled RMS, lo, hi)."""
    rng = np.random.default_rng(seed)
    cand = np.concatenate([c for c, _ in per_round_pairs])
    base = np.concatenate([b for _, b in per_round_pairs])
    point = rms(cand) - rms(base)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        cs, bs = [], []
        for c, b in per_round_pairs:
            n = len(c)
            if n == 0:
                continue
            blk = min(BLOCK, n)
            starts = rng.integers(0, n - blk + 1, size=int(np.ceil(n / blk)))
            idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:n]
            cs.append(c[idx]); bs.append(b[idx])
        diffs[i] = rms(np.concatenate(cs)) - rms(np.concatenate(bs))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)


def fmt_ci(p, lo, hi):
    verdict = "HELPS" if hi < 0 else ("HURTS" if lo > 0 else "no clear effect")
    return f"{p:+.3f} m  [95% CI {lo:+.3f}, {hi:+.3f}]  -> {verdict}"


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def exp_a(data):
    print("\n" + "=" * 78 + "\nEXP A - Vertical process noise q_v (horizontal q fixed 2.0)\n" + "=" * 78)
    rows, verr_by = [], {}
    base_h = {}
    for name, (z, t, rv, dt) in data.items():
        for qv in QV_GRID:
            res = kf_rts(z, rv, dt, q_v=qv)
            e_v, e_h = verr(res["rts"], t), herr(res["rts"], t)
            verr_by[(name, qv)] = e_v
            if qv == Q_H:
                base_h[name] = e_h
            rows.append({"round": name, "q_v": qv, "vert_rms": rms(e_v), "horiz_rms": rms(e_h)})
    grid = pd.DataFrame(rows)
    # horizontal invariance check
    hspread = grid.groupby("round").horiz_rms.agg(lambda s: s.max() - s.min()).max()
    print(grid.pivot(index="q_v", columns="round", values="vert_rms").round(3).to_string())
    print(f"Horizontal RMS spread across q_v (should be ~0): {hspread:.2e} m")

    loro, pairs = [], []
    names = list(data)
    for held in names:
        train = [n for n in names if n != held]
        score = {qv: rms(np.concatenate([verr_by[(n, qv)] for n in train])) for qv in QV_GRID}
        best = min(score, key=score.get)
        cand, base = verr_by[(held, best)], verr_by[(held, Q_H)]
        pairs.append((cand, base))
        loro.append({"held_out": held, "chosen_q_v": best,
                     "held_out_vert_rms_baseline": rms(base), "held_out_vert_rms_chosen": rms(cand)})
    loro = pd.DataFrame(loro)
    print("\nLeave-one-round-out:")
    print(loro.round(3).to_string(index=False))
    p, lo, hi = block_boot_diff(pairs)
    print("Pooled held-out vertical RMS change:", fmt_ci(p, lo, hi))
    grid.to_csv(f"{OUT_DIR}/expA_qv_grid.csv", index=False)
    loro.to_csv(f"{OUT_DIR}/expA_loro.csv", index=False)
    return {"loro": loro, "ci": (p, lo, hi), "hspread": hspread}


def exp_b(data):
    print("\n" + "=" * 78 + "\nEXP B - Two-pass RAIM before RTS\n" + "=" * 78)
    rows = []
    acc = {k: [] for k in ["h1", "h2", "v1", "v2", "nh1", "nh2", "nv1", "nv2", "h3", "v3"]}
    for name, (z, t, rv, dt) in data.items():
        plain = kf_rts(z, rv, dt)
        single = kf_rts(z, rv, dt, raim=True)
        twop, d = two_pass(z, rv, dt)
        n = len(z)
        hard = np.where(d > CHI2_HARD)[0]
        neigh = np.zeros(n, bool)
        for k in hard:
            neigh[max(0, k - 5):min(n, k + 6)] = True
        neigh[hard] = False
        E = {lab: (herr(r["rts"], t), verr(r["rts"], t)) for lab, r in
             [("plain", plain), ("single", single), ("two", twop)]}
        acc["h1"].append((E["two"][0], E["plain"][0])); acc["v1"].append((E["two"][1], E["plain"][1]))
        acc["h3"].append((E["single"][0], E["plain"][0])); acc["v3"].append((E["single"][1], E["plain"][1]))
        acc["nh1"].append((E["two"][0][neigh], E["plain"][0][neigh]))
        acc["nv1"].append((E["two"][1][neigh], E["plain"][1][neigh]))
        rows.append({"round": name, "n": n, "pass1_soft": int(((d > CHI2_SOFT) & (d <= CHI2_HARD)).sum()),
                     "pass1_hard": len(hard), "neighbour_epochs": int(neigh.sum()),
                     **{f"{lab}_h_rms": rms(E[lab][0]) for lab in E},
                     **{f"{lab}_v_rms": rms(E[lab][1]) for lab in E},
                     "plain_neigh_h_rms": rms(E["plain"][0][neigh]), "two_neigh_h_rms": rms(E["two"][0][neigh]),
                     "plain_neigh_v_rms": rms(E["plain"][1][neigh]), "two_neigh_v_rms": rms(E["two"][1][neigh])})
    tab = pd.DataFrame(rows)
    print(tab.round(3).T.to_string())
    out = {}
    for key, label in [("h1", "Two-pass vs plain, horizontal"), ("v1", "Two-pass vs plain, vertical"),
                       ("h3", "Single-pass RAIM vs plain, horizontal"), ("v3", "Single-pass RAIM vs plain, vertical"),
                       ("nh1", "Two-pass vs plain, spike-neighbour horizontal"),
                       ("nv1", "Two-pass vs plain, spike-neighbour vertical")]:
        out[key] = block_boot_diff(acc[key])
        print(f"{label:48s}: {fmt_ci(*out[key])}")
    tab.to_csv(f"{OUT_DIR}/expB_two_pass_raim.csv", index=False)
    return {"table": tab, "ci": out}


def probation_scale(dt, n, skip=None):
    """R multiplier: PROB_FACTOR for first PROB_N real fixes after a gap / blackout."""
    scale = np.ones(n)
    skip = np.zeros(n, bool) if skip is None else skip
    exits = [k for k in range(1, n) if (dt[k] > GAP_S) or (skip[k - 1] and not skip[k])]
    for k in exits:
        scale[k:k + PROB_N] = PROB_FACTOR
    return scale, exits


def exp_c(data):
    print("\n" + "=" * 78 + "\nEXP C - Tunnel-exit probation (R x10 for first 5 fixes after a gap)\n" + "=" * 78)
    out = {}
    # C1 real gaps
    rows, pf, pr = [], [], []
    for name, (z, t, rv, dt) in data.items():
        n = len(z)
        scale, exits = probation_scale(dt, n)
        win = np.zeros(n, bool)
        for k in exits:
            win[k:k + EXIT_WIN] = True
        base, prob = kf_rts(z, rv, dt), kf_rts(z, rv, dt, r_scale=scale)
        raw_h = herr(z, t)
        for k in exits:
            rows.append({"round": name, "gap_s": dt[k], "exit_idx": k,
                         "raw_exit_h_rms": rms(raw_h[k:k + EXIT_WIN]),
                         "fwd_base": rms(herr(base["fwd"], t)[k:k + EXIT_WIN]),
                         "fwd_prob": rms(herr(prob["fwd"], t)[k:k + EXIT_WIN]),
                         "rts_base": rms(herr(base["rts"], t)[k:k + EXIT_WIN]),
                         "rts_prob": rms(herr(prob["rts"], t)[k:k + EXIT_WIN])})
        pf.append((herr(prob["fwd"], t)[win], herr(base["fwd"], t)[win]))
        pr.append((herr(prob["rts"], t)[win], herr(base["rts"], t)[win]))
        rows_raw_normal = rms(raw_h[~win])
        rows.append({"round": name, "gap_s": np.nan, "exit_idx": -1, "raw_exit_h_rms": rows_raw_normal,
                     "fwd_base": np.nan, "fwd_prob": np.nan, "rts_base": np.nan, "rts_prob": np.nan})
    c1 = pd.DataFrame(rows)
    print("C1 real gaps (exit_idx=-1 rows = raw RMS on all NON-exit epochs, for comparison):")
    print(c1.round(3).to_string(index=False))
    out["c1_fwd"], out["c1_rts"] = block_boot_diff(pf), block_boot_diff(pr)
    print("C1 forward, exit-window horizontal:", fmt_ci(*out["c1_fwd"]))
    print("C1 RTS,     exit-window horizontal:", fmt_ci(*out["c1_rts"]))
    c1.to_csv(f"{OUT_DIR}/expC1_real_exits.csv", index=False)

    # C2 / C3 synthetic outages
    rng = np.random.default_rng(42)
    for tag, dirty in [("c2", False), ("c3", True)]:
        acc = {"fwd": [], "rts": []}
        n_out = 0
        for name, (z, t, rv, dt) in data.items():
            n = len(z)
            for s in range(30, n - 60, 40):
                skip = np.zeros(n, bool); skip[s:s + 30] = True
                zz = z.copy()
                ex = s + 30
                if dirty:
                    for j, mag in enumerate([6, 4, 3, 2, 1]):
                        ang = rng.uniform(0, 2 * np.pi)
                        zz[ex + j] += [mag * np.cos(ang), mag * np.sin(ang), mag * rng.choice([-1, 1])]
                scale, _ = probation_scale(dt, n, skip)
                base = kf_rts(zz, rv, dt, skip=skip)
                prob = kf_rts(zz, rv, dt, skip=skip, r_scale=scale)
                sl = slice(ex, ex + EXIT_WIN)
                for m in acc:
                    acc[m].append((herr(prob[m], t)[sl], herr(base[m], t)[sl]))
                n_out += 1
        lab = "C2 synthetic CLEAN exits" if not dirty else "C3 synthetic DIRTY exits"
        for m in acc:
            out[f"{tag}_{m}"] = block_boot_diff(acc[m])
            b = rms(np.concatenate([x[1] for x in acc[m]])); p = rms(np.concatenate([x[0] for x in acc[m]]))
            print(f"{lab} ({n_out} outages) {m.upper():3s}: base {b:.3f} m -> probation {p:.3f} m | "
                  f"{fmt_ci(*out[f'{tag}_{m}'])}")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {name: load_round(p) for name, p in ROUNDS}
    # sanity: reproduce existing plain-RTS horizontal numbers
    for name, (z, t, rv, dt) in data.items():
        r = kf_rts(z, rv, dt)
        print(f"[sanity] {name}: plain RTS H RMS {rms(herr(r['rts'], t)):.4f} m | V RMS {rms(verr(r['rts'], t)):.4f} m"
              f" | raw H RMS {rms(herr(z, t)):.4f} m")
    a = exp_a(data)
    b = exp_b(data)
    c = exp_c(data)
    summary = []
    summary.append(("A: q_v LORO, vertical", *a["ci"]))
    for k, lab in [("h1", "B: two-pass, horizontal"), ("v1", "B: two-pass, vertical"),
                   ("nh1", "B: two-pass, spike-neighbour H"), ("nv1", "B: two-pass, spike-neighbour V"),
                   ("h3", "B: single-pass RAIM, horizontal"), ("v3", "B: single-pass RAIM, vertical")]:
        summary.append((lab, *b["ci"][k]))
    for k, lab in [("c1_fwd", "C1: real exits, forward H"), ("c1_rts", "C1: real exits, RTS H"),
                   ("c2_fwd", "C2: synth clean exits, forward H"), ("c2_rts", "C2: synth clean exits, RTS H"),
                   ("c3_fwd", "C3: synth dirty exits, forward H"), ("c3_rts", "C3: synth dirty exits, RTS H")]:
        summary.append((lab, *c[k]))
    s = pd.DataFrame(summary, columns=["test", "rms_change_m", "ci_lo", "ci_hi"])
    s["verdict"] = np.where(s.ci_hi < 0, "HELPS", np.where(s.ci_lo > 0, "HURTS", "no clear effect"))
    s.to_csv(f"{OUT_DIR}/summary.csv", index=False)
    print("\n" + "=" * 78 + "\nSUMMARY (negative = error reduced)\n" + "=" * 78)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
