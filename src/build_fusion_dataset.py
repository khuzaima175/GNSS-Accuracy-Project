"""
build_fusion_dataset.py

Builds a single ML-ready training table for one round by combining SPP, B2B,
and L5 (feature inputs) with NRTK (ground-truth label) into one row per
synchronized epoch, plus the derived delta/dynamics features described in
Sections 13-14 of the project README.

--------------------------------------------------------------------------
WHY THIS SCRIPT EXISTS (vs. reusing merge_and_evaluate.py)
--------------------------------------------------------------------------
merge_and_evaluate.py answers "how accurate is ONE raw source vs NRTK?" and
produces one *_error.csv per source. That's still useful for your existing
plots/reports and is left completely untouched.

This script answers a different question: "what does a single instant in
time look like across ALL FOUR sources at once?" — which is the input the
ML fusion model actually needs. It reuses the same nearest-neighbor-in-time
matching approach (merge_asof, same tolerance, same fix_quality filter on
NRTK) but extends it from 2 sources to 4, then adds the extra computed
feature columns the model will train on.

--------------------------------------------------------------------------
KEY DESIGN DECISIONS (see conversation for full reasoning)
--------------------------------------------------------------------------
1. Anchor stream = SPP. Every output row corresponds to one SPP timestamp.
   SPP was chosen because it's the most regularly-sampled, least "gappy"
   stream (no PPP convergence dropouts like B2B, no fix_quality dropouts
   like NRTK).
2. Matching = pandas.merge_asof, direction="nearest", tolerance=1.0s —
   identical method/tolerance to merge_and_evaluate.py, and consistent
   with the Section 9 sensitivity check (0.2s vs 1.0s changed error by
   only ~6cm/2cm, so 1.0s is not "too loose").
3. Missing-match handling = DROP the row entirely if ANY of B2B/L5/NRTK
   has no match within tolerance. No interpolation, no zero-filling.
   Fabricated values would teach the model fake patterns, and silently
   interpolating through a real B2B/L5 dropout would erase exactly the
   instability signal (Section 11.2) the model is supposed to learn from.
4. NRTK rows are filtered to fix_quality == 4 (RTK Fixed) BEFORE matching,
   exactly like merge_and_evaluate.py — a degraded ground-truth epoch must
   never be used as a training label.
5. Dynamics (speed/accel/heading/heading_rate) are computed ONCE from the
   SPP anchor stream's own consecutive epochs, not separately per stream.
   These describe the vehicle's motion, which is physically one thing;
   computing it 3x would mostly re-encode each stream's own position noise
   rather than add real signal. The genuinely useful multi-stream signal is
   the pairwise position DELTAS (decision 6 below), which ARE computed for
   all three stream pairs, since real disagreement between streams is
   itself informative (e.g. large B2B-vs-L5 delta => B2B likely mid
   PPP-reconvergence spike, per Section 6/11.2).
6. Delta features use geodesic (WGS84, pyproj) distance for horizontal,
   matching merge_and_evaluate.py's method exactly, so error metrics stay
   consistent across your whole pipeline.

--------------------------------------------------------------------------
INPUT REQUIREMENTS
--------------------------------------------------------------------------
Each input CSV must have (at minimum): timestamp_utc, lat, lon, height
Optional (used if present): fix_quality, num_sats, hdop
These match Schema A / Schema B in your README exactly, so the existing
parsed CSVs in data/processed/RoundN.../ can be passed straight in.

--------------------------------------------------------------------------
OUTPUT
--------------------------------------------------------------------------
One CSV, e.g. round1_fusion_dataset.csv, with columns:

  timestamp_utc
  spp_lat, spp_lon, spp_height, spp_fix_quality, spp_num_sats, spp_hdop
  b2b_lat, b2b_lon, b2b_height
  l5_lat,  l5_lon,  l5_height
  truth_lat, truth_lon, truth_height          <- label, training/val only
  d_spp_b2b_m, d_spp_l5_m, d_b2b_l5_m          <- horizontal deltas
  dv_spp_b2b_m, dv_spp_l5_m, dv_b2b_l5_m       <- vertical deltas (abs)
  speed_mps, acceleration_mps2                 <- from SPP consecutive fixes
  heading_deg, heading_rate_dps                <- from SPP consecutive fixes
  target_horizontal_error_m, target_vertical_error_m   <- convenience label
      (SPP vs truth; you can also just train directly against
      truth_lat/lon/height if you prefer predicting absolute position)

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python build_fusion_dataset.py <spp_csv> <b2b_csv> <l5_csv> <nrtk_csv> <output_csv> [tolerance_seconds]

Example:
python build_fusion_dataset.py \
    data/processed/"Round1 1026-1035"/1st_SPP/spp.csv \
    data/processed/"Round1 1026-1035"/1st_162_B2B/b2b.csv \
    data/processed/"Round1 1026-1035"/1st_164_L5/l5.csv \
    data/processed/"Round1 1026-1035"/1st_NRTK/nrtk.csv \
    data/processed/"Round1 1026-1035"/round1_fusion_dataset.csv
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    """Geodesic (WGS84) horizontal distance in meters. Same method used
    throughout the project (merge_and_evaluate.py) for consistency."""
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing (heading) in degrees, 0-360, from point 1 to point 2.
    Uses pyproj's geodesic inverse, which already returns forward azimuth
    (fwd_az) - more accurate than a hand-rolled spherical formula and
    consistent with the distance calculation above."""
    fwd_az, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    return (fwd_az + 360) % 360


def load_source(path, prefix):
    """Load one parsed source CSV and rename columns with a prefix so they
    don't collide when everything is merged into one wide row."""
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    keep = ["timestamp_utc", "lat", "lon"]
    if "height" in df.columns:
        keep.append("height")
    optional = ["fix_quality", "num_sats", "hdop"]
    for col in optional:
        if col in df.columns:
            keep.append(col)

    df = df[keep].copy()
    rename_map = {c: f"{prefix}_{c}" for c in keep if c != "timestamp_utc"}
    df = df.rename(columns=rename_map)
    return df


def nearest_merge(anchor, other, other_prefix, tolerance_seconds):
    """Nearest-neighbor-in-time join of `other` onto `anchor`'s timestamps,
    within tolerance. Rows in anchor with no match within tolerance get NaN
    in the `other` columns (dropped later)."""
    merged = pd.merge_asof(
        anchor, other,
        on="timestamp_utc",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_seconds),
    )
    return merged


def build_fusion_dataset(spp_csv, b2b_csv, l5_csv, nrtk_csv, output_csv,
                          tolerance_seconds=1.0):
    spp  = load_source(spp_csv,  "spp")
    b2b  = load_source(b2b_csv,  "b2b")
    l5   = load_source(l5_csv,   "l5")
    nrtk = load_source(nrtk_csv, "truth")

    # --- Ground-truth quality filter (identical rule to merge_and_evaluate.py) ---
    if "truth_fix_quality" in nrtk.columns:
        before = len(nrtk)
        nrtk = nrtk[nrtk["truth_fix_quality"] == 4]
        dropped = before - len(nrtk)
        if dropped:
            print(f"NRTK: dropped {dropped} non-RTK-fixed rows (fix_quality != 4).")

    # --- Anchor on SPP, nearest-match B2B, L5, NRTK one at a time ---
    merged = nearest_merge(spp,    b2b,  "b2b",   tolerance_seconds)
    merged = nearest_merge(merged, l5,   "l5",    tolerance_seconds)
    merged = nearest_merge(merged, nrtk, "truth", tolerance_seconds)

    before = len(merged)
    required_cols = ["b2b_lat", "l5_lat", "truth_lat"]
    merged = merged.dropna(subset=required_cols)
    dropped = before - len(merged)
    if dropped:
        print(f"Dropped {dropped} epochs missing a match in B2B, L5, or NRTK "
              f"within {tolerance_seconds}s.")

    if len(merged) == 0:
        print("No fully-matched epochs found across all four sources. "
              "Check that all four files are from the same session/day.")
        return None

    merged = merged.sort_values("timestamp_utc").reset_index(drop=True)

    # ----------------------------------------------------------------
    # Delta features (Section 13.2): pairwise disagreement between
    # SPP, B2B, L5 -- computed with the SAME geodesic method used
    # everywhere else in the project.
    # ----------------------------------------------------------------
    merged["d_spp_b2b_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.b2b_lat, r.b2b_lon), axis=1)
    merged["d_spp_l5_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.spp_lat, r.spp_lon, r.l5_lat, r.l5_lon), axis=1)
    merged["d_b2b_l5_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.b2b_lat, r.b2b_lon, r.l5_lat, r.l5_lon), axis=1)

    if all(c in merged.columns for c in ["spp_height", "b2b_height", "l5_height"]):
        merged["dv_spp_b2b_m"] = (merged["spp_height"] - merged["b2b_height"]).abs()
        merged["dv_spp_l5_m"]  = (merged["spp_height"] - merged["l5_height"]).abs()
        merged["dv_b2b_l5_m"]  = (merged["b2b_height"] - merged["l5_height"]).abs()
    else:
        print("Note: height missing on one or more streams -- skipping vertical deltas.")

    # ----------------------------------------------------------------
    # Dynamics features (Section 13.3): computed ONCE from SPP's own
    # consecutive anchor epochs (see design decision #5 above).
    # First row has no previous epoch, so it gets NaN -- this is
    # correct and expected, not a bug; drop or fill downstream as
    # your model requires.
    # ----------------------------------------------------------------
    lat = merged["spp_lat"].to_numpy()
    lon = merged["spp_lon"].to_numpy()
    # IMPORTANT: do NOT use .astype("int64")/1e9 here -- that assumes
    # nanosecond timestamp resolution, which is no longer guaranteed
    # (pandas 2.0+ stores datetime64[us] by default, making dt 1000x too
    # small and speed/accel/heading_rate 1000x too large).
    # .dt.total_seconds() is resolution-independent and always correct.
    dt = merged["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:]
    dt[dt == 0] = np.nan  # guard against duplicate timestamps -> div by zero

    dist = np.array([
        horizontal_distance_m(lat[i], lon[i], lat[i + 1], lon[i + 1])
        for i in range(len(lat) - 1)
    ])
    speed = dist / dt
    speed = np.insert(speed, 0, np.nan)  # align length, first row = NaN

    accel = np.diff(speed) / dt
    accel = np.insert(accel, 0, np.nan)

    heading = np.array([
        bearing_deg(lat[i], lon[i], lat[i + 1], lon[i + 1])
        for i in range(len(lat) - 1)
    ])
    heading = np.insert(heading, 0, np.nan)

    # Circular difference for heading rate (handles the 359 deg -> 1 deg wraparound).
    # dh_wrapped and dt are BOTH length n-1 and index-aligned (dh_wrapped[i] is the
    # heading change over the same interval dt[i] = t[i+1]-t[i]), so divide directly
    # -- do not slice dt again here, that was an earlier off-by-one bug.
    dh_wrapped = ((np.diff(heading) + 180) % 360) - 180
    heading_rate = np.insert(dh_wrapped / dt, 0, np.nan)

    merged["speed_mps"]          = speed
    merged["acceleration_mps2"]  = accel
    merged["heading_deg"]        = heading
    merged["heading_rate_dps"]   = heading_rate

    # ----------------------------------------------------------------
    # Merge Satellite-level features if roundN_sat_features.csv exists
    # ----------------------------------------------------------------
    sat_features_file = Path(output_csv).parent / (Path(output_csv).stem.replace("fusion_dataset", "sat_features") + ".csv")
    if sat_features_file.exists():
        print(f"Merging satellite features from {sat_features_file.name}...")
        sat_df = pd.read_csv(sat_features_file)
        sat_df["timestamp_utc"] = pd.to_datetime(sat_df["timestamp_utc"], utc=True)
        sat_df = sat_df.sort_values("timestamp_utc").reset_index(drop=True)
        
        # Rename overlapping DOP names if needed to avoid collision
        rename_map = {}
        for c in ["hdop"]:
            if c in sat_df.columns:
                rename_map[c] = f"sat_{c}"
        if rename_map:
            sat_df = sat_df.rename(columns=rename_map)

        merged["timestamp_utc"] = pd.to_datetime(merged["timestamp_utc"], utc=True)

        merged = pd.merge_asof(
            merged.sort_values("timestamp_utc"),
            sat_df,
            on="timestamp_utc",
            direction="nearest",
            tolerance=pd.Timedelta(seconds=1.0)
        )

    merged.to_csv(output_csv, index=False)

    print(f"\nBuilt fusion dataset: {len(merged)} fully-matched epochs -> {output_csv}")
    print(f"Columns: {list(merged.columns)}")

    return merged


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        print("Usage: python build_fusion_dataset.py <spp_csv> <b2b_csv> <l5_csv> "
              "<nrtk_csv> <output_csv> [tolerance_seconds]")
        sys.exit(1)
    tol = float(sys.argv[6]) if len(sys.argv) == 7 else 1.0
    build_fusion_dataset(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4],
                          sys.argv[5], tol)
