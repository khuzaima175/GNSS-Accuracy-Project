"""
Merges a raw (noisy) GNSS CSV against a ground-truth (RTK) CSV, matching each
raw reading to the nearest ground-truth reading in time, and computes the
horizontal position error in meters.

Important: raw and ground-truth files were parsed independently, each using
ITS OWN first point as the local east/north/up reference — so their east_m/
north_m columns are NOT directly comparable. Instead, error is computed
directly from lat/lon using a geodesic distance formula, which sidesteps
that mismatch entirely and is more robust.

Usage:
    python merge_and_evaluate.py <raw_csv> <ground_truth_csv> <output_csv> [tolerance_seconds]

Output CSV columns:
    timestamp_utc, raw_lat, raw_lon, truth_lat, truth_lon,
    horizontal_error_m, time_diff_s
"""

import sys
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    """Geodesic (great-circle, WGS84-accurate) distance in meters between two points."""
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def merge_and_evaluate(raw_csv, truth_csv, output_csv, tolerance_seconds=1.0, require_rtk_fixed=True):
    raw = pd.read_csv(raw_csv, parse_dates=["timestamp_utc"])
    truth = pd.read_csv(truth_csv, parse_dates=["timestamp_utc"])

    if require_rtk_fixed and "fix_quality" in truth.columns:
        before_filter = len(truth)
        truth = truth[truth["fix_quality"] == 4]
        dropped = before_filter - len(truth)
        if dropped:
            print(f"Ground-truth: dropped {dropped} non-RTK-fixed rows (fix_quality != 4).")

    raw = raw.sort_values("timestamp_utc").rename(columns={"lat": "raw_lat", "lon": "raw_lon"})
    truth = truth.sort_values("timestamp_utc").rename(columns={"lat": "truth_lat", "lon": "truth_lon"})

    # Match each raw reading to the nearest ground-truth reading in time
    merged = pd.merge_asof(
        raw[["timestamp_utc", "raw_lat", "raw_lon"]],
        truth[["timestamp_utc", "truth_lat", "truth_lon"]],
        on="timestamp_utc",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_seconds),
    )

    before = len(merged)
    merged = merged.dropna(subset=["truth_lat", "truth_lon"])
    dropped = before - len(merged)
    if dropped:
        print(f"Dropped {dropped} raw rows with no ground-truth match within {tolerance_seconds}s.")

    if len(merged) == 0:
        print("No overlapping timestamps found between raw and ground truth files.")
        print("Check that both files are from the same day/session, and that the")
        print("ground-truth file's date wasn't defaulted to 1970-01-01 (no $GPRMC found).")
        return None

    merged["horizontal_error_m"] = merged.apply(
        lambda r: horizontal_distance_m(r["raw_lat"], r["raw_lon"], r["truth_lat"], r["truth_lon"]),
        axis=1,
    )

    merged.to_csv(output_csv, index=False)

    err = merged["horizontal_error_m"]
    print(f"Matched {len(merged)} points -> {output_csv}")
    print()
    print("Horizontal position error (meters):")
    print(f"  mean:   {err.mean():.3f}")
    print(f"  median: {err.median():.3f}")
    print(f"  std:    {err.std():.3f}")
    print(f"  min:    {err.min():.3f}")
    print(f"  max:    {err.max():.3f}")
    print(f"  95th percentile: {err.quantile(0.95):.3f}")

    return merged


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print("Usage: python merge_and_evaluate.py <raw_csv> <ground_truth_csv> <output_csv> [tolerance_seconds]")
        sys.exit(1)
    tol = float(sys.argv[4]) if len(sys.argv) == 5 else 1.0
    merge_and_evaluate(sys.argv[1], sys.argv[2], sys.argv[3], tol)
