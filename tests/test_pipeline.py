"""
tests/test_pipeline.py

Unit tests for core GNSS pipeline functions: geodesic computations,
coordinate transformations, ENU conversions, and Kalman filter behavior.

Run: python tests/test_pipeline.py
"""

import sys
from pathlib import Path
import numpy as np

# Add src/ directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gnss_utils import (
    horizontal_distance_m, bearing_deg,
    latlon_to_local_enu, local_enu_to_latlon,
    geodetic_to_ecef, ecef_to_geodetic,
)


def test_horizontal_distance_known():
    """Test geodesic distance between well-known points."""
    # Equator, 1 degree of longitude ≈ 111,320 m
    dist = horizontal_distance_m(0.0, 0.0, 0.0, 1.0)
    assert 111_000 < dist < 112_000, f"Equator 1deg lon should be ~111km, got {dist:.1f}m"

    # Same point should give 0
    dist = horizontal_distance_m(33.0, 73.0, 33.0, 73.0)
    assert dist < 0.001, f"Same point distance should be ~0, got {dist}m"

    # Known reference: Islamabad to Lahore ≈ 378 km
    dist = horizontal_distance_m(33.6844, 73.0479, 31.5204, 74.3587)
    assert 260_000 < dist < 290_000, f"Islamabad->Lahore should be ~270km, got {dist/1000:.1f}km"

    print("[PASS] horizontal_distance_m: known distances correct")


def test_bearing_known():
    """Test bearing between points."""
    # Due east
    b = bearing_deg(0.0, 0.0, 0.0, 1.0)
    assert 89 < b < 91, f"Due east bearing should be ~90deg, got {b:.1f}deg"

    # Due north
    b = bearing_deg(0.0, 0.0, 1.0, 0.0)
    assert b < 1 or b > 359, f"Due north bearing should be ~0deg, got {b:.1f}deg"

    # Due south
    b = bearing_deg(1.0, 0.0, 0.0, 0.0)
    assert 179 < b < 181, f"Due south bearing should be ~180deg, got {b:.1f}deg"

    # Due west
    b = bearing_deg(0.0, 1.0, 0.0, 0.0)
    assert 269 < b < 271, f"Due west bearing should be ~270deg, got {b:.1f}deg"

    print("[PASS] bearing_deg: known bearings correct")


def test_enu_roundtrip():
    """Test that ENU conversion round-trips correctly."""
    ref_lat, ref_lon, ref_h = 33.6844, 73.0479, 500.0

    # Displace by known amounts
    test_lat = ref_lat + 0.001  # ~111m north
    test_lon = ref_lon + 0.001  # ~93m east (at this latitude)
    test_h = ref_h + 5.0

    e, n, u = latlon_to_local_enu(test_lat, test_lon, test_h, ref_lat, ref_lon, ref_h)

    # ENU values should be in the right ballpark
    assert 80 < e < 110, f"East displacement should be ~93m, got {e:.1f}m"
    assert 100 < n < 120, f"North displacement should be ~111m, got {n:.1f}m"
    assert abs(u - 5.0) < 0.001, f"Up displacement should be 5.0m, got {u:.3f}m"

    # Round-trip back
    lat2, lon2, h2 = local_enu_to_latlon(e, n, u, ref_lat, ref_lon, ref_h)
    assert abs(lat2 - test_lat) < 1e-9, f"Lat round-trip error: {abs(lat2 - test_lat)}"
    assert abs(lon2 - test_lon) < 1e-9, f"Lon round-trip error: {abs(lon2 - test_lon)}"
    assert abs(h2 - test_h) < 1e-9, f"Height round-trip error: {abs(h2 - test_h)}"

    print("[PASS] ENU round-trip: correct within 1e-9 degrees")


def test_enu_zero_displacement():
    """Test that ENU of the reference point is exactly (0, 0, 0)."""
    ref_lat, ref_lon, ref_h = 33.6844, 73.0479, 500.0
    e, n, u = latlon_to_local_enu(ref_lat, ref_lon, ref_h, ref_lat, ref_lon, ref_h)
    assert abs(e) < 1e-12 and abs(n) < 1e-12 and abs(u) < 1e-12, \
        f"Reference point ENU should be (0,0,0), got ({e}, {n}, {u})"

    print("[PASS] ENU zero displacement: exact")


def test_ecef_roundtrip():
    """Test ECEF <-> geodetic round-trip."""
    lat, lon, h = 33.6844, 73.0479, 500.0

    x, y, z = geodetic_to_ecef(lat, lon, h)

    # ECEF values should be in the right range (Earth radius ~6.4M m)
    r = np.sqrt(x**2 + y**2 + z**2)
    assert 6.3e6 < r < 6.5e6, f"ECEF radius should be ~6.4M m, got {r:.0f}m"

    # Round-trip back
    lat2, lon2, h2 = ecef_to_geodetic(x, y, z)
    assert abs(lat2 - lat) < 1e-10, f"Lat round-trip error: {abs(lat2 - lat)}"
    assert abs(lon2 - lon) < 1e-10, f"Lon round-trip error: {abs(lon2 - lon)}"
    assert abs(h2 - h) < 1e-6, f"Height round-trip error: {abs(h2 - h)}"

    print("[PASS] ECEF round-trip: correct within 1e-10 degrees / 1e-6 m")


def test_ecef_equator():
    """Test ECEF at the equator/prime meridian."""
    lat, lon, h = 0.0, 0.0, 0.0
    x, y, z = geodetic_to_ecef(lat, lon, h)

    # At equator/prime meridian: X ≈ Earth_radius, Y ≈ 0, Z ≈ 0
    assert abs(y) < 1.0, f"Y at prime meridian should be ~0, got {y:.1f}"
    assert abs(z) < 1.0, f"Z at equator should be ~0, got {z:.1f}"
    assert 6.37e6 < x < 6.38e6, f"X at equator should be ~6.378M, got {x:.0f}"

    print("[PASS] ECEF equator: correct geometry")


def test_heading_wraparound():
    """Test the heading wraparound formula used in the pipeline."""
    def wrap_heading_diff(h1, h2):
        return ((h2 - h1 + 180) % 360) - 180

    assert abs(wrap_heading_diff(350, 10) - 20) < 1e-10, "350->10 should be +20deg"
    assert abs(wrap_heading_diff(10, 350) - (-20)) < 1e-10, "10->350 should be -20deg"
    assert abs(abs(wrap_heading_diff(0, 180)) - 180) < 1e-10, "0->180 should be ±180"
    assert abs(wrap_heading_diff(90, 90) - 0) < 1e-10, "90->90 should be 0deg"
    assert abs(wrap_heading_diff(1, 359) - (-2)) < 1e-10, "1->359 should be -2deg"
    assert abs(wrap_heading_diff(359, 1) - 2) < 1e-10, "359->1 should be +2deg"

    print("[PASS] Heading wraparound: all edge cases correct")


def test_kalman_filter_noise_reduction():
    """Test that the Kalman filter reduces noise on synthetic straight-line motion."""
    from kalman_refine import kalman_filter_track

    n = 100
    # Straight line motion: 1 m/s eastward
    east = np.arange(n, dtype=float)
    north = np.zeros(n)
    up = np.zeros(n)
    r_var = np.full(n, 1.0)  # 1 m² measurement noise
    dt_arr = np.ones(n)

    # Add noise to measurements
    np.random.seed(42)
    noisy_east = east + np.random.normal(0, 1.0, n)
    noisy_north = north + np.random.normal(0, 1.0, n)
    noisy_up = up + np.random.normal(0, 1.0, n)

    f_east, f_north, f_up = kalman_filter_track(
        noisy_east, noisy_north, noisy_up, r_var, dt_arr
    )

    # Filtered output should be closer to truth after convergence (skip first 20)
    raw_rms = np.sqrt(np.mean((noisy_east[20:] - east[20:])**2))
    filt_rms = np.sqrt(np.mean((f_east[20:] - east[20:])**2))

    assert filt_rms < raw_rms, \
        f"Kalman should reduce noise: raw_rms={raw_rms:.3f} > filt_rms={filt_rms:.3f}"
    assert np.all(np.isfinite(f_east)), "Kalman output has NaN/Inf — divergence!"
    assert np.all(np.isfinite(f_north)), "Kalman north output has NaN/Inf!"
    assert np.all(np.isfinite(f_up)), "Kalman up output has NaN/Inf!"

    print(f"[PASS] Kalman filter: noise RMS {raw_rms:.3f}m -> {filt_rms:.3f}m (no divergence)")


def test_kalman_filter_stationary():
    """Test Kalman filter on a stationary target (all measurements at same point)."""
    from kalman_refine import kalman_filter_track

    n = 50
    np.random.seed(123)
    noisy_east = np.random.normal(0, 0.5, n)
    noisy_north = np.random.normal(0, 0.5, n)
    noisy_up = np.random.normal(0, 0.5, n)
    r_var = np.full(n, 0.25)
    dt_arr = np.ones(n)

    f_east, f_north, f_up = kalman_filter_track(
        noisy_east, noisy_north, noisy_up, r_var, dt_arr
    )

    # After convergence, filtered should be closer to (0,0,0) than raw
    raw_rms = np.sqrt(np.mean(noisy_east[20:]**2 + noisy_north[20:]**2))
    filt_rms = np.sqrt(np.mean(f_east[20:]**2 + f_north[20:]**2))

    assert filt_rms < raw_rms, \
        f"Kalman should converge to mean: raw_rms={raw_rms:.3f} > filt_rms={filt_rms:.3f}"

    print(f"[PASS] Kalman stationary: converged to mean ({filt_rms:.3f}m vs raw {raw_rms:.3f}m)")


if __name__ == "__main__":
    test_horizontal_distance_known()
    test_bearing_known()
    test_enu_roundtrip()
    test_enu_zero_displacement()
    test_ecef_roundtrip()
    test_ecef_equator()
    test_heading_wraparound()
    test_kalman_filter_noise_reduction()
    test_kalman_filter_stationary()
    print("\n[ALL PIPELINE TESTS PASSED]")
