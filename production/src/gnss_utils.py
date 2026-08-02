"""
gnss_utils.py

Shared geodesic, coordinate transformation, and GNSS utility functions
used across the entire pipeline. Centralizes functions that were previously
duplicated in 8+ scripts to ensure consistency and reduce maintenance burden.

All functions use WGS84 ellipsoid parameters throughout, matching the
standard used by every other component in this project.
"""

import numpy as np
from pyproj import Geod, Transformer

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
GEOD = Geod(ellps="WGS84")
DEG_TO_M_LAT = 111_320.0  # meters per degree of latitude, WGS84 approx

# Reusable pyproj Transformer instances (thread-safe, stateless)
_to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
_to_geodetic = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)


# ---------------------------------------------------------------------------
# Geodesic distance and bearing
# ---------------------------------------------------------------------------
def horizontal_distance_m(lat1, lon1, lat2, lon2):
    """Geodesic (WGS84) horizontal distance in meters between two points."""
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing (heading) in degrees, 0-360, from point 1 to point 2.
    Uses pyproj's geodesic forward azimuth -- accurate and consistent with
    the distance calculation above."""
    fwd_az, _, _ = GEOD.inv(lon1, lat1, lon2, lat2)
    return (fwd_az + 360) % 360


# ---------------------------------------------------------------------------
# ECEF <-> Geodetic conversions
# ---------------------------------------------------------------------------
def geodetic_to_ecef(lat, lon, height):
    """lat/lon in decimal degrees, height in meters (ellipsoidal) -> ECEF X,Y,Z meters."""
    x, y, z = _to_ecef.transform(lon, lat, height)
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """ECEF X,Y,Z meters -> lat, lon (decimal degrees), height (meters ellipsoidal)."""
    lon, lat, height = _to_geodetic.transform(x, y, z)
    return lat, lon, height


# ---------------------------------------------------------------------------
# Local ENU tangent-plane conversions
# ---------------------------------------------------------------------------
def latlon_to_local_enu(lat, lon, height, ref_lat, ref_lon, ref_height):
    """Local flat-tangent-plane ENU displacement (meters) of (lat,lon,height)
    relative to (ref_lat,ref_lon,ref_height). Valid for small (meter-scale)
    displacements -- exactly the GNSS residual correction use case."""
    north = (lat - ref_lat) * DEG_TO_M_LAT
    east = (lon - ref_lon) * DEG_TO_M_LAT * np.cos(np.radians(ref_lat))
    up = height - ref_height
    return east, north, up


def local_enu_to_latlon(east, north, up, ref_lat, ref_lon, ref_height):
    """Inverse of latlon_to_local_enu."""
    lat = ref_lat + north / DEG_TO_M_LAT
    lon = ref_lon + east / (DEG_TO_M_LAT * np.cos(np.radians(ref_lat)))
    height = ref_height + up
    return lat, lon, height
