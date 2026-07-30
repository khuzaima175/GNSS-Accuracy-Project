"""
src/hatch_filter.py

Discrete Hatch Filter implementation for GNSS Carrier-Smoothed Pseudorange (CSP).

Smooths noisy pseudoranges (1-3 m noise) using millimeter-precise relative
Carrier Phase observations, detecting and resetting on cycle slips or signal loss.

Mathematical formulation:
    P_hat[k] = (1 / M) * P[k] + ((M - 1) / M) * (P_hat[k-1] + lambda_L * (Phi[k] - Phi[k-1]))
where M = min(epoch_count, M_max).
"""

import numpy as np
import pandas as pd

# Speed of light in m/s
C = 299792458.0

# Wavelengths in meters
WAVELENGTHS = {
    "L1": C / 1575.42e6,   # ~0.190294 m
    "L2": C / 1227.60e6,   # ~0.244210 m
    "L5": C / 1176.45e6,   # ~0.254820 m
    "B1": C / 1561.098e6,  # ~0.192039 m (BDS)
}


class HatchFilter:
    """
    Per-channel Hatch filter instance for a single satellite stream.
    """
    def __init__(self, m_max=100, wavelength=WAVELENGTHS["L1"], slip_threshold_m=0.5):
        self.m_max = m_max
        self.wavelength = wavelength
        self.slip_threshold_m = slip_threshold_m
        
        self.reset()

    def reset(self):
        self.m = 0
        self.last_p_hat = None
        self.last_phi = None
        self.last_timestamp = None

    def update(self, timestamp, pseudorange_m, carrier_phase_cycles, doppler_hz=None):
        """
        Processes one epoch observation.
        Returns:
            smoothed_p (float): Carrier-smoothed pseudorange in meters.
            slip_detected (bool): True if a cycle slip or filter reset occurred.
        """
        if pd.isna(pseudorange_m) or pd.isna(carrier_phase_cycles):
            self.reset()
            return pseudorange_m, True

        # First epoch in continuous track
        if self.m == 0 or self.last_p_hat is None or self.last_phi is None:
            self.m = 1
            self.last_p_hat = pseudorange_m
            self.last_phi = carrier_phase_cycles
            self.last_timestamp = timestamp
            return pseudorange_m, False

        # Time delta check
        if self.last_timestamp is not None:
            dt = (timestamp - self.last_timestamp).total_seconds() if isinstance(timestamp, pd.Timestamp) else 1.0
            if dt > 3.0 or dt <= 0:  # Gap larger than 3 seconds -> reset
                self.reset()
                self.m = 1
                self.last_p_hat = pseudorange_m
                self.last_phi = carrier_phase_cycles
                self.last_timestamp = timestamp
                return pseudorange_m, True

        delta_phi_cycles = carrier_phase_cycles - self.last_phi
        delta_phi_m = delta_phi_cycles * self.wavelength

        # Cycle Slip Detection
        slip_detected = False
        if abs(delta_phi_m) > 50.0:  # Unphysical step jump
            slip_detected = True
        elif doppler_hz is not None and not pd.isna(doppler_hz):
            # Check Doppler vs Phase step: delta_phi_m should match -doppler * wavelength * dt
            expected_delta_m = -doppler_hz * self.wavelength * dt
            if abs(delta_phi_m - expected_delta_m) > self.slip_threshold_m:
                slip_detected = True

        if slip_detected:
            self.m = 1
            p_hat = pseudorange_m
        else:
            self.m = min(self.m + 1, self.m_max)
            p_hat = (1.0 / self.m) * pseudorange_m + ((self.m - 1.0) / self.m) * (self.last_p_hat + delta_phi_m)

        self.last_p_hat = p_hat
        self.last_phi = carrier_phase_cycles
        self.last_timestamp = timestamp

        return p_hat, slip_detected


def apply_hatch_filter_to_dataframe(df, m_max=100, slip_threshold_m=0.5, freq="L1"):
    """
    Applies Hatch Filter across a raw observables DataFrame containing multiple satellites.
    
    DataFrame must contain: ['timestamp_utc', 'prn', 'pseudorange_m', 'carrier_phase_cycles']
    Adds columns:
        - smoothed_pseudorange_m
        - cycle_slip_flag
        - hatch_smoothing_gain_m (difference between raw and smoothed)
    """
    df = df.copy()
    if df.empty or "prn" not in df.columns:
        df["smoothed_pseudorange_m"] = np.nan
        df["cycle_slip_flag"] = False
        df["hatch_smoothing_gain_m"] = 0.0
        return df

    wavelength = WAVELENGTHS.get(freq, WAVELENGTHS["L1"])
    
    smoothed_list = []
    slip_list = []
    
    # Process satellite by satellite
    for prn, group in df.groupby("prn", sort=False):
        group = group.sort_values("timestamp_utc")
        fltr = HatchFilter(m_max=m_max, wavelength=wavelength, slip_threshold_m=slip_threshold_m)
        
        for idx, row in group.iterrows():
            dopp = row["doppler_hz"] if "doppler_hz" in row else None
            sm_p, slip = fltr.update(row["timestamp_utc"], row["pseudorange_m"], row["carrier_phase_cycles"], dopp)
            smoothed_list.append((idx, sm_p, slip))

    # Re-align with original DataFrame index
    smoothed_df = pd.DataFrame(smoothed_list, columns=["index", "smoothed_pseudorange_m", "cycle_slip_flag"]).set_index("index")
    df["smoothed_pseudorange_m"] = smoothed_df["smoothed_pseudorange_m"]
    df["cycle_slip_flag"] = smoothed_df["cycle_slip_flag"]
    df["hatch_smoothing_gain_m"] = (df["pseudorange_m"] - df["smoothed_pseudorange_m"]).abs()

    return df
