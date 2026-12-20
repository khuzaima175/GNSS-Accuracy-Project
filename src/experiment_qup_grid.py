"""
experiment_qup_grid.py

Careful follow-up on the vertical process-noise (q_v) result from
experiment_v2_loose_ends.py. Fixed protocol (decided before running):

1. Wide grid q_v in {0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 2.0}; horizontal q = 2.0.
2. Full curve per round (vertical RMS) so we can see where it flattens / turns up.
3. Leave-one-round-out selection, per-round gains reported (not only pooled).
4. Block bootstrap (20 epochs, 2000 resamples) on pooled held-out RMS change.
5. Ramp/lag stress test: epochs where TRUTH height is changing fastest
   (top 10% of |d truth_up / dt| and of |truth vertical accel|); report vertical
   RMS there vs the default. A too-tight q_v should show up here as lag.
6. Synthetic ramp test: add a smooth +6 m / 20 s flyover to truth AND measurements
   (same noise), measure vertical error during the ramp vs q_v. Clearly synthetic.
"""
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_v2_loose_ends import ROUNDS, Q_H, block_boot_diff, fmt_ci, kf_rts, load_round, rms, verr  # noqa: E402

GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 2.0]
OUT = "results/v2_loose_ends"


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {n: load_round(p) for n, p in ROUNDS}
    names = list(data)

    # 1-2. Curve
    errs, rows = {}, []
    for n, (z, t, rv, dt) in data.items():
        for qv in GRID:
            e = verr(kf_rts(z, rv, dt, q_v=qv)["rts"], t)
            errs[(n, qv)] = e
            rows.append({"round": n, "q_v": qv, "vert_rms": rms(e)})
    curve = pd.DataFrame(rows).pivot(index="q_v", columns="round", values="vert_rms")
    curve["pooled"] = [rms(np.concatenate([errs[(n, q)] for n in names])) for q in curve.index]
    print("Vertical RMS (m) of RTS by q_v:")
    print(curve.round(3).to_string())
    curve.to_csv(f"{OUT}/qup_curve.csv")

    # 3-4. LORO
    pairs, loro = [], []
    for held in names:
        train = [n for n in names if n != held]
        score = {q: rms(np.concatenate([errs[(n, q)] for n in train])) for q in GRID}
        best = min(score, key=score.get)
        c, b = errs[(held, best)], errs[(held, Q_H)]
        pairs.append((c, b))
        loro.append({"held_out": held, "chosen": best, "base": rms(b), "chosen_rms": rms(c),
                     "gain_m": rms(b) - rms(c)})
    print("\nLeave-one-round-out (selected on the other two rounds):")
    print(pd.DataFrame(loro).round(3).to_string(index=False))
    print("Pooled held-out vertical change:", fmt_ci(*block_boot_diff(pairs)))

    # fixed-value CIs for a few candidates (no selection, per round + pooled)
    print("\nFixed candidates vs q_v=2.0 (pooled, block bootstrap):")
    for q in [0.01, 0.03, 0.05, 0.1, 0.2]:
        pr = [(errs[(n, q)], errs[(n, Q_H)]) for n in names]
        print(f"  q_v={q:<5}: {fmt_ci(*block_boot_diff(pr))}")

    # 5. Real-data ramp stress: epochs where truth height moves fastest
    print("\nReal-data lag check (epochs with fastest TRUTH vertical motion, top 10%):")
    lag_rows = []
    for n, (z, t, rv, dt) in data.items():
        vel = np.abs(np.gradient(t[:, 2], np.cumsum(np.where(dt > 0, np.minimum(dt, 1.0), 1.0))))
        acc = np.abs(np.gradient(np.gradient(t[:, 2])))
        for lab, m in [("fast |dU/dt|", vel >= np.quantile(vel, 0.9)), ("high |d2U|", acc >= np.quantile(acc, 0.9))]:
            r = {"round": n, "subset": lab, "max_truth_vspeed_mps": float(vel.max())}
            for q in [0.01, 0.05, 0.2, 2.0]:
                r[f"q={q}"] = rms(errs.get((n, q), verr(kf_rts(z, rv, dt, q_v=q)["rts"], t))[m])
            lag_rows.append(r)
    lag = pd.DataFrame(lag_rows)
    print(lag.round(3).to_string(index=False))
    lag.to_csv(f"{OUT}/qup_real_lag_check.csv", index=False)

    # 6. Synthetic flyover ramp (clearly synthetic)
    print("\nSYNTHETIC flyover: +6 m over 20 s (smooth cosine), applied to truth and measurements:")
    syn = []
    for n, (z, t, rv, dt) in data.items():
        m = len(z)
        s0 = m // 3
        ramp = np.zeros(m)
        ramp[s0:s0 + 20] = 3 * (1 - np.cos(np.pi * np.arange(20) / 19))
        ramp[s0 + 20:] = 6.0
        zz, tt = z.copy(), t.copy()
        zz[:, 2] += ramp
        tt[:, 2] += ramp
        sl = slice(s0, s0 + 30)
        r = {"round": n}
        for q in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 2.0]:
            r[f"q={q}"] = rms(verr(kf_rts(zz, rv, dt, q_v=q)["rts"], tt)[sl])
        syn.append(r)
    syn = pd.DataFrame(syn)
    print(syn.round(3).to_string(index=False))
    syn.to_csv(f"{OUT}/qup_synthetic_ramp.csv", index=False)


if __name__ == "__main__":
    main()
