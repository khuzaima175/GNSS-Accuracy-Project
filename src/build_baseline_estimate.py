"""
build_baseline_estimate.py

STAGE 1 of the ML roadmap: a classical, non-machine-learning baseline that
combines SPP + B2B + L5 into one "best guess" position per epoch, using
inverse-variance weighted averaging in ECEF (Cartesian) coordinates.

This exists to answer one question before any ML is trained: "does simply
combining the three streams with real statistics already beat B2B/L5 alone?"
If the ML fusion model (Stage 2/3) can't beat THIS, it's not adding value.

--------------------------------------------------------------------------
WHY ECEF, NOT LAT/LON, FOR THE AVERAGING
--------------------------------------------------------------------------
Averaging latitude/longitude directly is not mathematically sound: a degree
of longitude covers very different physical distances depending on
latitude, and lat/lon is not a flat Cartesian space. ECEF (Earth-Centered,
Earth-Fixed X/Y/Z, meters) IS a proper Cartesian space, so a weighted
average there is a genuine weighted average with no geometric distortion.
We convert back to lat/lon/height only at the very end, for reporting and
error computation (to stay consistent with merge_and_evaluate.py).

--------------------------------------------------------------------------
WEIGHTING METHOD
--------------------------------------------------------------------------
Each stream's weight = 1 / variance, i.e. more precise epochs count more.

  - B2B, L5: if the parsed CSV has std_x/std_y/std_z (BESTXYZA-derived
    Schema A columns), variance = mean(std_x^2, std_y^2, std_z^2) computed
    PER EPOCH. This means a PPP-reconvergence spike (large reported std)
    automatically gets down-weighted at exactly the epochs where it
    matters -- no manual tuning needed.
  - If std_x/y/z are missing (e.g. dropped somewhere upstream, or the
    source file is GGA-only / Schema B), the script falls back to a FIXED
    variance per stream based on the empirical mean errors in Section 5 of
    the README, and prints a warning so you know the weighting is coarser
    than it could be.
  - SPP never carries std_x/y/z (raw NMEA fix_quality=1). It gets a fixed,
    deliberately conservative variance so it barely influences the
    average, rather than being dropped outright -- keeps the method
    general in case a future SPP source does report better precision.

Both a WEIGHTED and a plain UNIFORM average are computed and reported side
by side, so you can see whether weighting helps at all, not just whether
fusion beats a single source.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
python build_baseline_estimate.py <spp_csv> <b2b_csv> <l5_csv> <nrtk_csv> <output_csv> [tolerance_seconds]
"""

import sys
import numpy as np
import pandas as pd
from pyproj import Geod, Transformer

GEOD = Geod(ellps="WGS84")

# Fixed fallback std-dev (meters) used ONLY when a stream has no per-epoch
# std_x/y/z available. Based on Section 5's empirical mean horizontal error
# ranges. These are coarse and clearly documented as a fallback, not the
# preferred path.
FALLBACK_STD_M = {
    "spp": 10.0,   # SPP: reflects its known ~9-13m typical error
    "b2b": 1.5,    # B2B: mid-point of its 0.5-3.1m observed range
    "l5": 0.9,     # L5: mid-point of its 0.7-1.1m observed range
}
# SPP's fixed variance, used even when B2B/L5 have per-epoch std, since SPP
# never reports its own per-epoch precision.
SPP_FIXED_STD_M = FALLBACK_STD_M["spp"]

_to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
_to_geodetic = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)


def geodetic_to_ecef(lat, lon, height):
    """lat/lon in decimal degrees, height in meters (ellipsoidal) -> ECEF X,Y,Z meters."""
    x, y, z = _to_ecef.transform(lon, lat, height)
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """ECEF X,Y,Z meters -> lat, lon (decimal degrees), height (meters ellipsoidal)."""
    lon, lat, height = _to_geodetic.transform(x, y, z)
    return lat, lon, height


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def load_full_source(path, prefix):
    """Load a parsed source CSV, keeping lat/lon/height PLUS std_x/y/z and
    ecef_x/y/z if present (unlike build_fusion_dataset.py's loader, which
    strips these -- this script needs them for weighting)."""
    df = pd.read_csv(path, parse_dates=["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    keep = ["timestamp_utc", "lat", "lon"]
    for col in ["height", "fix_quality", "std_x", "std_y", "std_z",
                "ecef_x", "ecef_y", "ecef_z"]:
        if col in df.columns:
            keep.append(col)

    df = df[keep].copy()
    rename_map = {c: f"{prefix}_{c}" for c in keep if c != "timestamp_utc"}
    return df.rename(columns=rename_map)


def nearest_merge(anchor, other, tolerance_seconds):
    return pd.merge_asof(
        anchor, other, on="timestamp_utc", direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_seconds),
    )


def epoch_variance(df, prefix, fallback_std):
    """Return a per-row variance (m^2) for a stream: per-epoch from std_x/y/z
    if available, else a constant fallback. Also returns whether the
    per-epoch path was used (for the printed warning)."""
    cols = [f"{prefix}_std_x", f"{prefix}_std_y", f"{prefix}_std_z"]
    if all(c in df.columns for c in cols):
        var = (df[cols[0]] ** 2 + df[cols[1]] ** 2 + df[cols[2]] ** 2) / 3.0
        # Guard against zero/garbage std values producing infinite weight
        var = var.replace(0, np.nan)
        if var.isna().any():
            var = var.fillna(fallback_std ** 2)
        return var, True
    else:
        return pd.Series(fallback_std ** 2, index=df.index), False


def build_baseline(spp_csv, b2b_csv, l5_csv, nrtk_csv, output_csv, tolerance_seconds=1.0):
    spp = load_full_source(spp_csv, "spp")
    b2b = load_full_source(b2b_csv, "b2b")
    l5 = load_full_source(l5_csv, "l5")
    nrtk = load_full_source(nrtk_csv, "truth")

    if "truth_fix_quality" in nrtk.columns:
        before = len(nrtk)
        nrtk = nrtk[nrtk["truth_fix_quality"] == 4]
        if before - len(nrtk):
            print(f"NRTK: dropped {before - len(nrtk)} non-RTK-fixed rows.")

    merged = nearest_merge(spp, b2b, tolerance_seconds)
    merged = nearest_merge(merged, l5, tolerance_seconds)
    merged = nearest_merge(merged, nrtk, tolerance_seconds)

    before = len(merged)
    merged = merged.dropna(subset=["b2b_lat", "l5_lat", "truth_lat"])
    if before - len(merged):
        print(f"Dropped {before - len(merged)} epochs missing a full match "
              f"across B2B/L5/NRTK (same rule as build_fusion_dataset.py).")
    if len(merged) == 0:
        print("No fully-matched epochs -- nothing to build a baseline from.")
        return None
    merged = merged.sort_values("timestamp_utc").reset_index(drop=True)

    # --- Convert every stream to ECEF ---
    # Prefer the receiver's own ecef_x/y/z if already present (B2B/L5 raw
    # BESTXYZA); otherwise derive it from lat/lon/height.
    def ecef_columns(df, prefix):
        if all(c in df.columns for c in [f"{prefix}_ecef_x", f"{prefix}_ecef_y", f"{prefix}_ecef_z"]):
            return df[f"{prefix}_ecef_x"], df[f"{prefix}_ecef_y"], df[f"{prefix}_ecef_z"]
        x, y, z = geodetic_to_ecef(
            df[f"{prefix}_lat"].to_numpy(),
            df[f"{prefix}_lon"].to_numpy(),
            df[f"{prefix}_height"].to_numpy(),
        )
        return pd.Series(x, index=df.index), pd.Series(y, index=df.index), pd.Series(z, index=df.index)

    spp_x, spp_y, spp_z = ecef_columns(merged, "spp")
    b2b_x, b2b_y, b2b_z = ecef_columns(merged, "b2b")
    l5_x, l5_y, l5_z = ecef_columns(merged, "l5")

    # --- Per-epoch variance / weight for each stream ---
    var_spp = pd.Series(SPP_FIXED_STD_M ** 2, index=merged.index)
    var_b2b, b2b_per_epoch = epoch_variance(merged, "b2b", FALLBACK_STD_M["b2b"])
    var_l5, l5_per_epoch = epoch_variance(merged, "l5", FALLBACK_STD_M["l5"])

    print(f"B2B weighting: {'per-epoch (std_x/y/z found)' if b2b_per_epoch else 'FALLBACK fixed variance (std_x/y/z NOT found)'}")
    print(f"L5  weighting: {'per-epoch (std_x/y/z found)' if l5_per_epoch else 'FALLBACK fixed variance (std_x/y/z NOT found)'}")
    print(f"SPP weighting: fixed variance ({SPP_FIXED_STD_M} m std) -- SPP never reports per-epoch precision.")

    w_spp = 1.0 / var_spp
    w_b2b = 1.0 / var_b2b
    w_l5 = 1.0 / var_l5
    w_sum = w_spp + w_b2b + w_l5

    weighted_x = (w_spp * spp_x + w_b2b * b2b_x + w_l5 * l5_x) / w_sum
    weighted_y = (w_spp * spp_y + w_b2b * b2b_y + w_l5 * l5_y) / w_sum
    weighted_z = (w_spp * spp_z + w_b2b * b2b_z + w_l5 * l5_z) / w_sum

    uniform_x = (spp_x + b2b_x + l5_x) / 3.0
    uniform_y = (spp_y + b2b_y + l5_y) / 3.0
    uniform_z = (spp_z + b2b_z + l5_z) / 3.0

    w_lat, w_lon, w_h = ecef_to_geodetic(weighted_x.to_numpy(), weighted_y.to_numpy(), weighted_z.to_numpy())
    u_lat, u_lon, u_h = ecef_to_geodetic(uniform_x.to_numpy(), uniform_y.to_numpy(), uniform_z.to_numpy())

    merged["weighted_lat"], merged["weighted_lon"], merged["weighted_height"] = w_lat, w_lon, w_h
    merged["uniform_lat"], merged["uniform_lon"], merged["uniform_height"] = u_lat, u_lon, u_h

    # --- Errors vs. NRTK, same convention as merge_and_evaluate.py ---
    merged["weighted_horizontal_error_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.weighted_lat, r.weighted_lon, r.truth_lat, r.truth_lon), axis=1)
    merged["weighted_vertical_error_m"] = (merged["weighted_height"] - merged["truth_height"]).abs()

    merged["uniform_horizontal_error_m"] = merged.apply(
        lambda r: horizontal_distance_m(r.uniform_lat, r.uniform_lon, r.truth_lat, r.truth_lon), axis=1)
    merged["uniform_vertical_error_m"] = (merged["uniform_height"] - merged["truth_height"]).abs()

    merged.to_csv(output_csv, index=False)

    we = merged["weighted_horizontal_error_m"]
    ue = merged["uniform_horizontal_error_m"]
    print(f"\nBuilt baseline: {len(merged)} epochs -> {output_csv}\n")
    print("Weighted-average horizontal error (m):")
    print(f"  mean: {we.mean():.3f}  median: {we.median():.3f}  rms: {np.sqrt((we**2).mean()):.3f}")
    print("Uniform-average horizontal error (m):")
    print(f"  mean: {ue.mean():.3f}  median: {ue.median():.3f}  rms: {np.sqrt((ue**2).mean()):.3f}")
    print("\nCompare these to your existing round*_b2b_error.csv / round*_l5_error.csv")
    print("mean/median values to see whether combining beats the best single source.")

    return merged


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        print("Usage: python build_baseline_estimate.py <spp_csv> <b2b_csv> <l5_csv> "
              "<nrtk_csv> <output_csv> [tolerance_seconds]")
        sys.exit(1)
    tol = float(sys.argv[6]) if len(sys.argv) == 7 else 1.0
    build_baseline(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], tol)
