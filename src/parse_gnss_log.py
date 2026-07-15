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
from pathlib import Path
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


def parse_gga_full(line):
    """
    Parse a $GPGGA sentence, keeping lat/lon/alt/time/fix info for standalone
    use (when no #BESTXYZA/ECEF data exists in the file, e.g. the RTK ground
    truth log which only has GGA sentences).
    """
    try:
        fields = line.strip().split(",")
        if len(fields) < 10 or fields[6] in ("", "0"):
            return None  # no fix

        time_str = fields[1]  # HHMMSS.ss
        raw_lat = fields[2]
        lat_dir = fields[3]
        raw_lon = fields[4]
        lon_dir = fields[5]
        fix_quality = int(fields[6])
        num_sats = int(fields[7]) if fields[7] else None
        hdop = float(fields[8]) if fields[8] else None
        altitude = float(fields[9]) if fields[9] else None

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
            "time_str": time_str,
            "lat": lat,
            "lon": lon,
            "height": altitude,
            "fix_quality": fix_quality,
            "num_sats": num_sats,
            "hdop": hdop,
        }
    except (ValueError, IndexError):
        return None


def find_date_in_file(filepath):
    """
    Recover a ddmmyy date string for use in timestamp construction.

    Strategy (in order):
      1. Scan for a $GPRMC sentence — the authoritative source.
      2. Try to extract an 8-digit numeric date from the filename,
         e.g. '21082024_1030hrs1st' -> '210824'  (ddmmyy).
      3. Try to parse a "DD Mon YYYY" date from the filename,
         e.g. '21 Aug 2024_Propak NRTK1st.gps' -> '210824'  (ddmmyy).
         This handles NRTK .gps files that contain no $GPRMC line.
    """
    import re
    MONTHS = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
        "may": "05", "jun": "06", "jul": "07", "aug": "08",
        "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }

    # 1. Try $GPRMC
    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("$GPRMC"):
                fields = line.strip().split(",")
                if len(fields) > 9 and len(fields[9]) == 6:
                    return fields[9]  # ddmmyy

    stem = Path(filepath).stem

    # 2. Numeric ddmmyyyy in filename (e.g. 21082024)
    m = re.search(r'(\d{2})(\d{2})(\d{4})', stem)
    if m:
        dd, mm, yyyy = m.group(1), m.group(2), m.group(3)
        return f"{dd}{mm}{yyyy[2:]}"  # -> ddmmyy

    # 3. "DD Mon YYYY" in filename (e.g. "21 Aug 2024")
    m = re.search(r'(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})', stem)
    if m:
        dd = m.group(1).zfill(2)
        mm = MONTHS.get(m.group(2).lower())
        yy = m.group(3)[2:]
        if mm:
            return f"{dd}{mm}{yy}"  # -> ddmmyy

    return None



def time_str_to_utc(time_str, ddmmyy):
    """Combine HHMMSS.ss + ddmmyy into a UTC datetime."""
    hh = int(time_str[0:2])
    mm = int(time_str[2:4])
    ss = float(time_str[4:])
    if ddmmyy:
        dd = int(ddmmyy[0:2])
        mo = int(ddmmyy[2:4])
        yy = 2000 + int(ddmmyy[4:6])
    else:
        dd, mo, yy = 1, 1, 1970  # placeholder if no date found
    base = datetime.datetime(yy, mo, dd, hh, mm, tzinfo=datetime.timezone.utc)
    return base + datetime.timedelta(seconds=ss)


def llh_to_enu_flat(lat, lon, h, ref_lat, ref_lon, ref_h):
    """
    Simple flat-earth approximation converting lat/lon/height to local East-
    North-Up meters. Accurate to within a few cm over distances up to tens of
    km, which is more than sufficient for this project's baseline lengths.
    Used when no ECEF data is available (GGA-only files, e.g. ground truth).
    """
    import math

    lat_r = math.radians(ref_lat)
    meters_per_deg_lat = 111132.92 - 559.82 * math.cos(2 * lat_r) + 1.175 * math.cos(4 * lat_r)
    meters_per_deg_lon = 111412.84 * math.cos(lat_r) - 93.5 * math.cos(3 * lat_r)

    east = (lon - ref_lon) * meters_per_deg_lon
    north = (lat - ref_lat) * meters_per_deg_lat
    up = (h - ref_h) if (h is not None and ref_h is not None) else 0.0

    return east, north, up


def is_bestxyza_file(filepath):
    """Quick scan to check whether the file contains any #BESTXYZA records."""
    with open(filepath, "r", errors="ignore") as f:
        for i, line in enumerate(f):
            if line.startswith("#BESTXYZA"):
                return True
            if i > 5000:  # don't scan huge files forever
                break
    return False


def parse_gga_only_file(filepath):
    """Parse a file that only contains $GPGGA sentences (e.g. RTK ground truth)."""
    ddmmyy = find_date_in_file(filepath)
    if ddmmyy is None:
        print(f"  [WARN] No date found in file or filename for {Path(filepath).name} — timestamps will be 1970-01-01")
    records = []
    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("$GPGGA"):
                gga = parse_gga_full(line)
                if gga:
                    gga["timestamp_utc"] = time_str_to_utc(gga["time_str"], ddmmyy)
                    records.append(gga)
    return records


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


def parse_file(input_path):
    """
    Public API for batch_parse.py and other callers.

    Parses a single GNSS log file (auto-detects format) and returns a clean
    DataFrame plus a short format label string.

    Returns:
        (df, fmt)  where fmt is "BESTXYZA" or "GGA-only"
        (None, fmt) if no records were found
    """
    if is_bestxyza_file(input_path):
        fmt = "BESTXYZA"
        records = parse_log_file(input_path)
        if not records:
            return None, fmt

        df = pd.DataFrame(records)

        # Filter out invalid solutions
        if "pos_type" in df.columns:
            df = df[df["pos_type"] != "NONE"]
        if "ecef_x" in df.columns:
            df = df[(df["ecef_x"] != 0.0) & (df["ecef_y"] != 0.0) & (df["ecef_z"] != 0.0)]

        if len(df) == 0:
            return None, fmt

        # Timestamps from GPS week/seconds
        df["timestamp_utc"] = df.apply(
            lambda r: gps_time_to_utc(r["gps_week"], r["seconds_of_week"]), axis=1
        )

        # ECEF -> lat/lon/height (authoritative, high-precision position)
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

    else:
        fmt = "GGA-only"
        records = parse_gga_only_file(input_path)
        if not records:
            return None, fmt

        df = pd.DataFrame(records)

        # Local ENU meters, relative to the first point in the file (flat-earth approx)
        ref_lat, ref_lon, ref_h = df.iloc[0][["lat", "lon", "height"]]
        enu = df.apply(
            lambda r: llh_to_enu_flat(r["lat"], r["lon"], r["height"], ref_lat, ref_lon, ref_h),
            axis=1,
        )
        df["east_m"] = enu.apply(lambda t: t[0])
        df["north_m"] = enu.apply(lambda t: t[1])
        df["up_m"] = enu.apply(lambda t: t[2])

        cols = [
            "timestamp_utc", "lat", "lon", "height",
            "east_m", "north_m", "up_m",
            "fix_quality", "num_sats", "hdop",
        ]

    cols = [c for c in cols if c in df.columns]
    return df[cols], fmt


def main(input_path, output_path):
    """CLI entry point: parse one file and write to a CSV."""
    df, fmt = parse_file(input_path)
    if df is None or len(df) == 0:
        print(f"No valid records found ({fmt}). Check the file format.")
        return
    print(f"Detected {fmt} format.")
    df.to_csv(output_path, index=False)
    print(f"Parsed {len(df)} records -> {output_path}")
    print(df.head())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python parse_gnss_log.py <input_file> <output_csv>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])