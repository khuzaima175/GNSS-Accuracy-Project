"""
src/doppler_multipath_filter.py

Doppler Multipath Rejection Filter.

Uses Doppler shift observations to compute instant range rate (m/s) and compares it
with code pseudorange rate (dP/dt). Signals bouncing off buildings (multipath/NLOS)
exhibit severe discrepancies due to distorted radio wave arrival angles.

Physics formulation:
    v_doppler = - (C / f0) * Doppler_Hz
    v_code = (P[k] - P[k-1]) / dt
    Doppler Residual: |v_doppler - v_code|
"""

import numpy as np
import pandas as pd

C = 299792458.0
FREQ_L1 = 1575.42e6
LAMBDA_L1 = C / FREQ_L1  # ~0.190294 m


def compute_doppler_range_rate(doppler_hz, wavelength=LAMBDA_L1):
    """
    Converts Doppler frequency shift (Hz) to range rate (m/s).
    Negative Doppler means satellite is moving closer (range decreasing).
    """
    if pd.isna(doppler_hz):
        return np.nan
    return -doppler_hz * wavelength


def filter_doppler_multipath(df, velocity_threshold_ms=2.5, wavelength=LAMBDA_L1):
    """
    Evaluates per-satellite Doppler vs. Code range rate consistency across epochs.
    
    DataFrame requirements: ['timestamp_utc', 'prn', 'pseudorange_m', 'doppler_hz']
    Adds columns:
        - doppler_range_rate_ms
        - code_range_rate_ms
        - doppler_residual_ms
        - is_multipath_nlos (bool flag for rejection)
    """
    df = df.copy()
    if df.empty or "prn" not in df.columns:
        df["doppler_range_rate_ms"] = np.nan
        df["code_range_rate_ms"] = np.nan
        df["doppler_residual_ms"] = np.nan
        df["is_multipath_nlos"] = False
        return df

    doppler_rr = []
    code_rr = []
    residuals = []
    nlos_flags = []

    for prn, group in df.groupby("prn", sort=False):
        group = group.sort_values("timestamp_utc")
        
        last_p = None
        last_t = None
        
        for idx, row in group.iterrows():
            d_hz = row.get("doppler_hz", np.nan)
            p_m = row.get("pseudorange_m", np.nan)
            t_utc = row.get("timestamp_utc")

            v_d = compute_doppler_range_rate(d_hz, wavelength)
            v_c = np.nan
            res = np.nan
            nlos = False

            if last_p is not None and last_t is not None and not pd.isna(p_m):
                dt = (t_utc - last_t).total_seconds() if isinstance(t_utc, pd.Timestamp) else 1.0
                if 0 < dt <= 3.0:
                    v_c = (p_m - last_p) / dt
                    if not pd.isna(v_d):
                        res = abs(v_d - v_c)
                        if res > velocity_threshold_ms:
                            nlos = True

            last_p = p_m
            last_t = t_utc

            doppler_rr.append((idx, v_d, v_c, res, nlos))

    res_df = pd.DataFrame(doppler_rr, columns=["index", "doppler_range_rate_ms", "code_range_rate_ms", "doppler_residual_ms", "is_multipath_nlos"]).set_index("index")
    
    df["doppler_range_rate_ms"] = res_df["doppler_range_rate_ms"]
    df["code_range_rate_ms"] = res_df["code_range_rate_ms"]
    df["doppler_residual_ms"] = res_df["doppler_residual_ms"]
    df["is_multipath_nlos"] = res_df["is_multipath_nlos"]

    return df
