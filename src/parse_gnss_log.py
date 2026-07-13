"""
GNSS log parser for NovAtel-style .nmea / .gps / .sol log files.

Parses two record types found in these logs:
  - $GPGGA           : standard NMEA position sentence (quick human-readable fix)
  - #BESTXYZA        : NovAtel proprietary log, ECEF X/Y/Z position + std devs
                        (this is the important one — has position type, e.g. SINGLE,
                        NARROW_INT, RTK_FIXED, etc., which tells you solution quality)

Usage:
    python parse_gnss_log.py <input_file> <output_csv>

Output CSV columns:
    gps_week, seconds_of_week, timestamp_utc,
    pos_type, ecef_x, ecef_y, ecef_z,
    std_x, std_y, std_z,
    lat, lon, height,
    east_m, north_m, up_m   (local ENU relative to the first fix in the file)
"""

import sys
import re
import datetime
import pandas as pd
from pyproj import Transformer

# --- GPS time constants ---
GPS_EPOCH = datetime.datetime(1980, 1, 6, 0, 0, 0, tzinfo=datetime.timezone.utc)
LEAP_SECONDS = 18  # valid for 2024-2026; GPS time is ahead of UTC by this many seconds


def gps_time_to_utc(week, seconds_of_week):
    """Convert GPS week + seconds-of-week to a UTC datetime."""
    delta = datetime.timedelta(weeks=week, seconds=seconds_of_week - LEAP_SECONDS)
    return GPS_EPOCH + delta


def parse_bestxyza(line):
    """
    Parse a #BESTXYZA sentence.
    Format (fields after the ';'):
      sol_status,pos_type,X,Y,Z,stdX,stdY,stdZ,
      vel_sol_status,vel_type,vX,vY,vZ,stdvX,stdvY,stdvZ,
      base_id,diff_age,sol_age,#SVs,#SVsUsed,...
    Header (before ';') contains: log_name,port,seq,idle,time_status,week,seconds_of_week,...
    """
    try:
        header, body = line.strip().split(";", 1)
        header_fields = header.split(",")
        # header_fields: ['#BESTXYZA', 'COM1', '0', '60.0', 'FINESTEERING', week, sec_of_week, ...]
        week = int(header_fields[5])
        sec_of_week = float(header_fields[6])

        body_fields = body.split(",")
        pos_type = body_fields[1]
        ecef_x = float(body_fields[2])
        ecef_y = float(body_fields[3])
        ecef_z = float(body_fields[4])
        std_x = float(body_fields[5])
        std_y = float(body_fields[6])
        std_z = float(body_fields[7])

        return {
            "gps_week": week,
            "seconds_of_week": sec_of_week,
            "pos_type": pos_type,
            "ecef_x": ecef_x,
            "ecef_y": ecef_y,
            "ecef_z": ecef_z,
            "std_x": std_x,
            "std_y": std_y,
            "std_z": std_z,
        }
    except (ValueError, IndexError):
        return None


def parse_gga(line):
    """
    Parse a $GPGGA sentence (comma separated, standard NMEA).
    Fields: $GPGGA,time,lat,N/S,lon,E/W,fix_quality,num_sats,hdop,alt,M,geoid_sep,M,,checksum
    Lat/Lon are in NMEA ddmm.mmmm format, not decimal degrees.
    """
    try:
        fields = line.strip().split(",")
        if len(fields) < 10 or fields[6] in ("", "0"):
            return None  # no fix

        raw_lat = fields[2]
        lat_dir = fields[3]
        raw_lon = fields[4]
        lon_dir = fields[5]
        fix_quality = int(fields[6])
        num_sats = int(fields[7]) if fields[7] else None
        hdop = float(fields[8]) if fields[8] else None
        altitude = float(fields[9]) if fields[9] else None

        # NMEA ddmm.mmmm -> decimal degrees
        lat_deg = int(float(raw_lat) / 100)
        lat_min = float(raw_lat) - lat_deg * 100
        lat = lat_deg + lat_min / 60.0
        if lat_dir == "S":
            lat = -lat

        lon_deg = int(float(raw_lon) / 100)
        lon_min = float(raw_lon) - lon_deg * 100
        lon = lon_deg + lon_min / 60.0
        if lon_dir == "W":
            lon = -lon

        return {
            "gga_lat": lat,
            "gga_lon": lon,
            "gga_alt": altitude,
            "fix_quality": fix_quality,
            "num_sats": num_sats,
            "hdop": hdop,
        }
    except (ValueError, IndexError):
        return None


def ecef_to_llh(x, y, z):
    """Convert ECEF X,Y,Z (meters, WGS84) to lat, lon, height."""
    transformer = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    lon, lat, h = transformer.transform(x, y, z)
    return lat, lon, h


def ecef_to_enu(x, y, z, ref_x, ref_y, ref_z, ref_lat, ref_lon):
    """
    Convert ECEF X,Y,Z to local East-North-Up meters relative to a reference
    ECEF point, using the standard ECEF-diff rotation matrix. This avoids
    proj-pipeline unit issues and is the standard approach for short baselines.
    """
    import math

    dx = x - ref_x
    dy = y - ref_y
    dz = z - ref_z

    lat_r = math.radians(ref_lat)
    lon_r = math.radians(ref_lon)

    sin_lat, cos_lat = math.sin(lat_r), math.cos(lat_r)
    sin_lon, cos_lon = math.sin(lon_r), math.cos(lon_r)

    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz

    return east, north, up


def parse_log_file(filepath):
    """Parse a mixed GGA/BESTXYZA log file into a list of merged records."""
    records = []
    pending_gga = None

    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("$GPGGA"):
                gga = parse_gga(line)
                if gga:
                    pending_gga = gga
            elif line.startswith("#BESTXYZA"):
                bxyz = parse_bestxyza(line)
                if bxyz:
                    record = dict(bxyz)
                    if pending_gga:
                        record.update(pending_gga)
                    records.append(record)
                    pending_gga = None  # consume it

    return records


def main(input_path, output_path):
    records = parse_log_file(input_path)
    if not records:
        print("No valid records found. Check the file format.")
        return

    df = pd.DataFrame(records)

    # Timestamps from GPS week/seconds
    df["timestamp_utc"] = df.apply(
        lambda r: gps_time_to_utc(r["gps_week"], r["seconds_of_week"]), axis=1
    )

    # ECEF -> lat/lon/height (this is the authoritative, high-precision position)
    llh = df.apply(lambda r: ecef_to_llh(r["ecef_x"], r["ecef_y"], r["ecef_z"]), axis=1)
    df["lat"] = llh.apply(lambda t: t[0])
    df["lon"] = llh.apply(lambda t: t[1])
    df["height"] = llh.apply(lambda t: t[2])

    # Local ENU meters, relative to the first point in the file
    ref_x, ref_y, ref_z = df.iloc[0][["ecef_x", "ecef_y", "ecef_z"]]
    ref_lat, ref_lon = df.iloc[0][["lat", "lon"]]
    enu = df.apply(
        lambda r: ecef_to_enu(
            r["ecef_x"], r["ecef_y"], r["ecef_z"], ref_x, ref_y, ref_z, ref_lat, ref_lon
        ),
        axis=1,
    )
    df["east_m"] = enu.apply(lambda t: t[0])
    df["north_m"] = enu.apply(lambda t: t[1])
    df["up_m"] = enu.apply(lambda t: t[2])

    cols = [
        "gps_week", "seconds_of_week", "timestamp_utc", "pos_type",
        "ecef_x", "ecef_y", "ecef_z", "std_x", "std_y", "std_z",
        "lat", "lon", "height", "east_m", "north_m", "up_m",
        "fix_quality", "num_sats", "hdop",
    ]
    cols = [c for c in cols if c in df.columns]
    df = df[cols]

    df.to_csv(output_path, index=False)
    print(f"Parsed {len(df)} records -> {output_path}")
    print(df.head())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python parse_gnss_log.py <input_file> <output_csv>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])