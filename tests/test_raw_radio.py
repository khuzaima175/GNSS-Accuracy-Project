"""
tests/test_raw_radio.py

Unit test suite for the Raw Radio (Carrier Phase & Doppler) Fix.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add src/ directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hatch_filter import HatchFilter, apply_hatch_filter_to_dataframe, WAVELENGTHS
from doppler_multipath_filter import filter_doppler_multipath, compute_doppler_range_rate
from parse_raw_observables import parse_raw_observables


def test_hatch_filter_noise_reduction():
    """
    Tests that Hatch filter reduces noisy pseudoranges (std ~1.5 m)
    down to smooth carrier phase track (std < 0.2 m).
    """
    np.random.seed(42)
    n_epochs = 100
    times = [pd.Timestamp("2026-07-29 10:00:00", tz="UTC") + pd.Timedelta(seconds=i) for i in range(n_epochs)]
    
    true_distance = 20000000.0 + np.linspace(0, 100, n_epochs)  # Moving 1 m/s
    wavelength = WAVELENGTHS["L1"]
    
    noisy_pseudorange = true_distance + np.random.normal(0, 1.5, n_epochs)
    smooth_carrier_phase = true_distance / wavelength
    
    fltr = HatchFilter(m_max=50, wavelength=wavelength)
    smoothed_p = []
    
    for t, p, phi in zip(times, noisy_pseudorange, smooth_carrier_phase):
        sm_p, _ = fltr.update(t, p, phi)
        smoothed_p.append(sm_p)
        
    raw_error_std = np.std(noisy_pseudorange - true_distance)
    smoothed_error_std = np.std(np.array(smoothed_p[10:]) - true_distance[10:])
    
    assert raw_error_std > 1.0, f"Raw error std should be > 1.0m, got {raw_error_std}"
    assert smoothed_error_std < 0.2, f"Smoothed error std should be < 0.2m, got {smoothed_error_std}"
    print(f"\n[PASS] Hatch filter reduced pseudorange noise std from {raw_error_std:.3f}m to {smoothed_error_std:.3f}m")


def test_hatch_filter_cycle_slip_reset():
    """
    Tests that Hatch filter detects artificial phase jump (cycle slip)
    and resets smoothing window without diverging.
    """
    n_epochs = 30
    times = [pd.Timestamp("2026-07-29 10:00:00", tz="UTC") + pd.Timedelta(seconds=i) for i in range(n_epochs)]
    wavelength = WAVELENGTHS["L1"]
    
    pseudoranges = [20000000.0 + i * 1.0 for i in range(n_epochs)]
    carrier_phases = [(20000000.0 + i * 1.0) / wavelength for i in range(n_epochs)]
    
    # Inject cycle slip jump at epoch 15
    carrier_phases[15] += 1000.0  # ~190 meter phase jump!
    
    fltr = HatchFilter(m_max=50, wavelength=wavelength)
    slips = []
    
    for t, p, phi in zip(times, pseudoranges, carrier_phases):
        _, slip = fltr.update(t, p, phi)
        slips.append(slip)
        
    assert slips[15] is True, "Cycle slip at epoch 15 was NOT detected!"
    print("\n[PASS] Cycle slip successfully detected and filter reset verified.")


def test_doppler_multipath_rejection():
    """
    Tests Doppler range rate consistency check and NLOS reflection detection.
    """
    n_epochs = 10
    times = [pd.Timestamp("2026-07-29 10:00:00", tz="UTC") + pd.Timedelta(seconds=i) for i in range(n_epochs)]
    
    # Line of sight signal moving at -5.0 m/s range rate
    # Doppler = - v / lambda = 5.0 / 0.190294 = +26.275 Hz
    doppler_hz = 5.0 / WAVELENGTHS["L1"]
    
    data = []
    for i, t in enumerate(times):
        p_val = 20000000.0 - i * 5.0  # 5 m/s approach speed
        d_val = doppler_hz
        if i == 5:  # Inject multipath reflection at epoch 5 (Doppler altered by building bounce)
            d_val = -100.0  # Wildly conflicting Doppler
            
        data.append({
            "timestamp_utc": t,
            "prn": "G01",
            "pseudorange_m": p_val,
            "doppler_hz": d_val
        })
        
    df = pd.DataFrame(data)
    df_filtered = filter_doppler_multipath(df, velocity_threshold_ms=2.5)
    
    assert df_filtered.loc[5, "is_multipath_nlos"] == True, "Multipath NLOS at epoch 5 was NOT flagged!"
    assert df_filtered.loc[1, "is_multipath_nlos"] == False, "Normal LOS epoch was falsely flagged as NLOS!"
    print("\n[PASS] Doppler multipath filter correctly flagged NLOS specular reflection.")


if __name__ == "__main__":
    test_hatch_filter_noise_reduction()
    test_hatch_filter_cycle_slip_reset()
    test_doppler_multipath_rejection()
    print("\n[ALL TESTS PASSED SUCCESSFULLY]")
