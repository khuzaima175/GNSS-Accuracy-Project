"""
Merges a raw (noisy) GNSS CSV against a ground-truth (RTK) CSV, matching each
raw reading to the nearest ground-truth reading in time, and computes:
  - horizontal_error_m    : geodesic (lat/lon) distance, meters
  - vertical_error_m      : signed height difference, meters (raw_height - truth_height)
  - vertical_error_abs_m  : absolute vertical error, meters
  - error_3d_m            : combined 3D error = sqrt(horizontal^2 + vertical^2)

Important: raw and ground-truth files were parsed independently, each using
ITS OWN first point as the local east/north/up reference — so their east_m/
north_m/up_m columns are NOT directly comparable. Horizontal error is
computed directly from lat/lon using a geodesic distance formula, and
vertical error is computed directly from the height column (an absolute
ellipsoidal height, not relative like up_m, so it IS directly comparable
between files — assuming both were parsed with the geoid-separation fix
in parse_gnss_log.py so MSL and ellipsoidal heights aren't mixed).

By default, ground-truth rows that aren't RTK-Fixed (fix_quality != 4) are
dropped before matching, since a degraded ground-truth epoch (e.g. a brief
RTK dropout) would otherwise show up as a fake large error in the RAW data
when really it's the ground truth itself that briefly went bad.

Usage:
    python merge_and_evaluate.py <raw_csv> <ground_truth_csv> <output_csv> [tolerance_seconds]

Output CSV columns:
    timestamp_utc, raw_lat, raw_lon, raw_height, truth_lat, truth_lon, truth_height,
    horizontal_error_m, vertical_error_m, vertical_error_abs_m, error_3d_m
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

    has_raw_height = "height" in raw.columns
    has_truth_height = "height" in truth.columns

    raw_cols = ["timestamp_utc", "lat", "lon"] + (["height"] if has_raw_height else [])
    truth_cols = ["timestamp_utc", "lat", "lon"] + (["height"] if has_truth_height else [])

    raw = raw.sort_values("timestamp_utc")[raw_cols].rename(
        columns={"lat": "raw_lat", "lon": "raw_lon", "height": "raw_height"}
    )
    truth = truth.sort_values("timestamp_utc")[truth_cols].rename(
        columns={"lat": "truth_lat", "lon": "truth_lon", "height": "truth_height"}
    )

    # Match each raw reading to the nearest ground-truth reading in time
    merged = pd.merge_asof(
        raw, truth,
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

    have_vertical = has_raw_height and has_truth_height and "raw_height" in merged.columns
    if have_vertical:
        merged["vertical_error_m"] = merged["raw_height"] - merged["truth_height"]
        merged["vertical_error_abs_m"] = merged["vertical_error_m"].abs()
        merged["error_3d_m"] = (
            merged["horizontal_error_m"] ** 2 + merged["vertical_error_m"] ** 2
        ) ** 0.5
    else:
        print("Note: height not available in one or both files — skipping vertical error.")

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

    if have_vertical:
        verr = merged["vertical_error_abs_m"]
        d3 = merged["error_3d_m"]
        print()
        print("Vertical position error, absolute (meters):")
        print(f"  mean:   {verr.mean():.3f}")
        print(f"  median: {verr.median():.3f}")
        print(f"  std:    {verr.std():.3f}")
        print(f"  min:    {verr.min():.3f}")
        print(f"  max:    {verr.max():.3f}")
        print(f"  95th percentile: {verr.quantile(0.95):.3f}")
        print()
        print("Combined 3D position error (meters):")
        print(f"  mean:   {d3.mean():.3f}")
        print(f"  median: {d3.median():.3f}")

    return merged


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print("Usage: python merge_and_evaluate.py <raw_csv> <ground_truth_csv> <output_csv> [tolerance_seconds]")
        sys.exit(1)
    tol = float(sys.argv[4]) if len(sys.argv) == 5 else 1.0
    merge_and_evaluate(sys.argv[1], sys.argv[2], sys.argv[3], tol)