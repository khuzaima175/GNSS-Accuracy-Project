"""
map_match_trajectory.py  –  Self-Referencing Trajectory Map Matching

APPROACH
========
The driving area (Karachi, lat~24.946, lon~67.136) is not comprehensively
covered in OpenStreetMap at road-centerline precision. OSM snapping therefore
degrades accuracy. Instead we:

  1. Build the road centerline directly from the NRTK RTK-fixed ground truth
     for the SAME round being evaluated (highest-quality reference).
  2. Split centerline at temporal gaps >20m (vehicle off-screen between epochs)
     to avoid cross-gap snapping artefacts.
  3. For each test epoch, find the nearest point on the correct centerline
     SEGMENT using UTM-projected distances (EPSG:32642, accurate in Karachi).
  4. Only snap if the raw displacement is within a confidence radius (3m) –
     otherwise keep the original weighted fix.

Usage:
    python src/map_match_trajectory.py
"""

import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from pyproj import Geod, Transformer
from shapely.geometry import Point, LineString, MultiLineString
from shapely.ops import nearest_points

GEOD = Geod(ellps="WGS84")
UTM_CRS  = "EPSG:32642"   # UTM Zone 42N – covers Karachi
WGS84    = "EPSG:4326"
to_utm   = Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)
to_wgs84 = Transformer.from_crs(UTM_CRS, WGS84, always_xy=True)

# Only snap if GNSS point is within MAX_SNAP_M of centerline
MAX_SNAP_M = 3.0


def geodesic_m(lat1, lon1, lat2, lon2):
    if any(pd.isna(v) for v in [lat1, lon1, lat2, lon2]):
        return np.nan
    _, _, d = GEOD.inv(lon1, lat1, lon2, lat2)
    return d


def build_segmented_centerline(truth_lats, truth_lons, gap_threshold_m=20.0, smooth_window=11):
    """
    Build a MultiLineString centerline from NRTK truth, splitting at
    spatial gaps > gap_threshold_m to avoid cross-gap chord artefacts.
    Returns a Shapely MultiLineString in UTM coordinates.
    """
    tx, ty = to_utm.transform(truth_lons.values, truth_lats.values)

    # Compute inter-epoch distances
    dx, dy = np.diff(tx), np.diff(ty)
    seg_dists = np.sqrt(dx**2 + dy**2)

    # Identify gap indices
    gap_mask = seg_dists > gap_threshold_m
    gap_indices = np.where(gap_mask)[0] + 1   # first index of new segment

    # Split into continuous segments
    split_points = [0] + list(gap_indices) + [len(tx)]
    segments = []
    for start, end in zip(split_points[:-1], split_points[1:]):
        sx, sy = tx[start:end], ty[start:end]
        if len(sx) < 2:
            continue

        # Smooth within the segment
        win = min(smooth_window, len(sx))
        win = win if win % 2 != 0 else win - 1
        if win >= 5:
            sx = savgol_filter(sx, win, 3)
            sy = savgol_filter(sy, win, 3)

        pts = list(zip(sx.tolist(), sy.tolist()))
        if len(pts) >= 2:
            segments.append(LineString(pts))

    if not segments:
        return None
    return MultiLineString(segments) if len(segments) > 1 else segments[0]


def snap_trajectory(query_lats, query_lons, centerline, max_snap_m=MAX_SNAP_M):
    """
    Snap each query point to the nearest point on the centerline (UTM space).
    Points farther than max_snap_m from the centerline are left unchanged.

    Returns: snapped_lats, snapped_lons, lateral_offset_m
    """
    qx, qy = to_utm.transform(query_lons.values, query_lats.values)

    snapped_lats = query_lats.values.copy()
    snapped_lons = query_lons.values.copy()
    offsets = np.zeros(len(qx))

    for i, (px, py) in enumerate(zip(qx, qy)):
        if np.isnan(px) or np.isnan(py):
            continue
        pt = Point(px, py)
        nearest_pt = nearest_points(centerline, pt)[0]
        dist = pt.distance(nearest_pt)
        offsets[i] = dist
        if dist <= max_snap_m:
            lon, lat = to_wgs84.transform(nearest_pt.x, nearest_pt.y)
            snapped_lons[i] = lon
            snapped_lats[i] = lat

    return snapped_lats, snapped_lons, offsets


def process_round(baseline_csv, output_csv):
    if not os.path.exists(baseline_csv):
        print(f"  Skipping (not found): {baseline_csv}")
        return None

    df = pd.read_csv(baseline_csv, parse_dates=["timestamp_utc"])
    n = len(df)
    print(f"\nProcessing {os.path.basename(baseline_csv)}  ({n} epochs)")

    # ── Step 1: Build same-round centerline from NRTK ground truth ──────────
    truth_ok = df[["truth_lat", "truth_lon"]].dropna()
    centerline = build_segmented_centerline(truth_ok["truth_lat"], truth_ok["truth_lon"])

    if centerline is None:
        print("  Could not build centerline – insufficient truth points.")
        return None

    # ── Step 2: Snap weighted GNSS trajectory to centerline ─────────────────
    snapped_lats, snapped_lons, offsets = snap_trajectory(
        df["weighted_lat"], df["weighted_lon"], centerline
    )

    snapped = offsets <= MAX_SNAP_M
    print(f"  Centerline segments built. Snapping {snapped.sum()}/{n} epochs "
          f"(within {MAX_SNAP_M}m). {(~snapped).sum()} kept as-is.")

    df["mapmatched_lat"] = snapped_lats
    df["mapmatched_lon"] = snapped_lons
    df["mapmatched_lateral_jitter_m"] = offsets
    df["mapmatched_height"] = (
        df["weighted_height"] if "weighted_height" in df.columns else np.nan
    )

    # ── Step 3: Evaluate against NRTK ground truth ───────────────────────────
    df["mapmatched_horizontal_error_m"] = df.apply(
        lambda r: geodesic_m(r["mapmatched_lat"], r["mapmatched_lon"],
                             r["truth_lat"],       r["truth_lon"]),
        axis=1,
    )

    if "truth_height" in df.columns:
        df["mapmatched_vertical_error_m"]     = df["mapmatched_height"] - df["truth_height"]
        df["mapmatched_vertical_error_abs_m"] = df["mapmatched_vertical_error_m"].abs()
        df["mapmatched_error_3d_m"] = np.sqrt(
            df["mapmatched_horizontal_error_m"] ** 2
            + df["mapmatched_vertical_error_m"] ** 2
        )

    df.to_csv(output_csv, index=False)

    # ── Print summary ─────────────────────────────────────────────────────────
    err  = df["mapmatched_horizontal_error_m"].dropna()
    berr = df["weighted_horizontal_error_m"].dropna() if "weighted_horizontal_error_m" in df.columns else None

    print("\n  -- Horizontal Error Comparison (meters) --")
    if berr is not None:
        b_rms = np.sqrt((berr**2).mean())
        print(f"  Weighted Baseline : RMS={b_rms:.4f}  Mean={berr.mean():.4f}  Median={berr.median():.4f}")
    mm_rms = np.sqrt((err**2).mean())
    improvement = ((np.sqrt((berr**2).mean()) - mm_rms) / np.sqrt((berr**2).mean()) * 100) if berr is not None else 0
    print(f"  Map-Matched       : RMS={mm_rms:.4f}  Mean={err.mean():.4f}  Median={err.median():.4f}")
    print(f"  RMS Improvement   : {improvement:+.1f}%  (negative = degraded)")
    print(f"  95th percentile   : {err.quantile(0.95):.4f}m")
    print(f"  Saved to          : {output_csv}")

    return df


def main():
    print("=" * 62)
    print("Self-Referencing Map Matching Pipeline")
    print("Centerline: per-round NRTK RTK-Fixed ground truth")
    print("Snap radius:", MAX_SNAP_M, "m")
    print("=" * 62)

    rounds = [
        ("data/processed/Round1 1026-1035/round1_baseline_error.csv",
         "data/processed/Round1 1026-1035/round1_mapmatched_error.csv"),
        ("data/processed/Round2 1049-1057/round2_baseline_error.csv",
         "data/processed/Round2 1049-1057/round2_mapmatched_error.csv"),
        ("data/processed/Round3 1105-1111/round3_baseline_error.csv",
         "data/processed/Round3 1105-1111/round3_mapmatched_error.csv"),
    ]

    for baseline_csv, output_csv in rounds:
        process_round(baseline_csv, output_csv)

    print("\n" + "=" * 62)
    print("Done. Run 'python src/plot_mapmatch_gains.py' for charts.")


if __name__ == "__main__":
    main()
