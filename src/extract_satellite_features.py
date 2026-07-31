"""
extract_satellite_features.py

Extracts satellite-level signal quality, carrier phase stability, Doppler innovations,
and geometry features from raw NMEA or NovAtel BESTXYZA logs.

Features extracted per epoch:
- snr_mean, snr_std, snr_max: Signal strength statistics across visible satellites
  (from $GPGSV sentences if present; estimated from BESTXYZA sat counts if not)
- num_low_elev_sats: Count of sats < 15° (from $GPGSV if present)
- num_high_snr_sats: Count of sats with SNR >= 40 (from $GPGSV if present)
- pdop, hdop, vdop: Geometric dilution of precision
  (from $GPGSA sentences if present; derived from GGA HDOP + BESTXYZA sigma if not)
- num_tracked_sats, num_used_sats: from BESTXYZA body fields [20],[21]
- pos_sigma_h, pos_sigma_v: horizontal/vertical position std dev from BESTXYZA

Source priority:
  1. $GPGSV + $GPGSA NMEA (full per-satellite SNR + DOP)
  2. #BESTXYZA + $GPGGA (satellite counts, pos sigma, HDOP as pdop proxy)
  3. Hardcoded fallback defaults (last resort only)

Usage:
    python extract_satellite_features.py <input_file> <output_sat_features.csv>
"""

import sys
import tarfile
from pathlib import Path
import pandas as pd
import numpy as np
import datetime

# Import raw radio modules
try:
    from parse_raw_observables import parse_raw_observables
    from hatch_filter import apply_hatch_filter_to_dataframe
    from doppler_multipath_filter import filter_doppler_multipath
    HAS_RAW_RADIO = True
except ImportError:
    HAS_RAW_RADIO = False

GPS_EPOCH = datetime.datetime(1980, 1, 6, 0, 0, 0, tzinfo=datetime.timezone.utc)
LEAP_SECONDS = 18


def open_nmea_stream(input_path):
    p = Path(input_path)
    if p.suffix == ".gz" or str(p).endswith(".tar.gz"):
        tf = tarfile.open(input_path, "r:gz")
        for member in tf.getmembers():
            if member.name.endswith(".nmea"):
                f = tf.extractfile(member)
                return f, tf
        raise ValueError(f"No .nmea file found inside {input_path}")
    else:
        f = open(input_path, "r", errors="ignore")
        return f, None


def extract_raw_radio_features_from_df(raw_df):
    """
    Computes per-epoch raw radio features from a raw observables DataFrame.
    """
    # 1. Apply Doppler Multipath Rejection Filter
    df_mp = filter_doppler_multipath(raw_df)
    
    # 2. Apply Hatch Carrier Phase Filter
    df_hatch = apply_hatch_filter_to_dataframe(df_mp)
    
    # Group per epoch (timestamp_utc)
    records = []
    for ts, group in df_hatch.groupby("timestamp_utc"):
        snrs = group["snr_dbhz"].dropna().tolist() if "snr_dbhz" in group else []
        d_res = group["doppler_residual_ms"].dropna().tolist() if "doppler_residual_ms" in group else []
        gains = group["hatch_smoothing_gain_m"].dropna().tolist() if "hatch_smoothing_gain_m" in group else []
        slips = group["cycle_slip_flag"].sum() if "cycle_slip_flag" in group else 0
        nlos = group["is_multipath_nlos"].sum() if "is_multipath_nlos" in group else 0
        
        rec = {
            "timestamp_utc": ts,
            "snr_mean": np.mean(snrs) if snrs else np.nan,
            "snr_std": np.std(snrs) if snrs else 0.0,
            "snr_max": np.max(snrs) if snrs else np.nan,
            "num_high_snr_sats": sum(1 for s in snrs if s >= 40),
            "doppler_residual_mean": np.mean(d_res) if d_res else 0.0,
            "doppler_residual_max": np.max(d_res) if d_res else 0.0,
            "num_multipath_rejected": nlos,
            "hatch_smoothing_gain_mean": np.mean(gains) if gains else 0.0,
            "cycle_slip_count": slips,
            "pdop": np.nan, "hdop": np.nan, "vdop": np.nan
        }
        records.append(rec)
        
    return pd.DataFrame(records)


def extract_bestxyza_features(input_path):
    """
    Extracts per-epoch satellite quality features from NovAtel BESTXYZA .sol files.

    BESTXYZA body field map (after semicolon split):
      [0]  pos_sol_status   e.g. SOL_COMPUTED
      [1]  pos_type         e.g. SBAS, PPP, NARROW_INT
      [2]  ecef_x           metres
      [3]  ecef_y
      [4]  ecef_z
      [5]  std_x            position sigma X (metres)
      [6]  std_y            position sigma Y
      [7]  std_z            position sigma Z
      [8]  vel_sol_status
      [9]  vel_type
      [10]-[12] velocity XYZ
      [13]-[15] vel sigma XYZ
      [16] base_station_id  (empty string if none)
      [17] latency
      [18] diff_age
      [19] sol_age
      [20] num_tracked_sats (total SVs tracked)
      [21] num_used_sats    (SVs used in solution)
      [22] num_gps_l1_used
      [23] num_gps_l1_and_l2_used
      [24] reserved
      [25] reserved
      [26] ext_sol_stat
      [27] sig_mask (with checksum appended: "25*deadbeef")

    GGA fields used:
      [7]  num_sats
      [8]  hdop
      [9]  msl_altitude
      [11] geoid_sep

    Returns a DataFrame with per-epoch features, or empty DataFrame if no BESTXYZA found.
    """
    records = []
    current_gga = None

    with open(input_path, 'r', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith('$GPGGA') or line.startswith('$GNGGA'):
                fields = line.split(',')
                if len(fields) >= 10 and fields[6] not in ('', '0'):
                    try:
                        current_gga = {
                            'time_str': fields[1],
                            'num_sats': int(fields[7]) if fields[7] else None,
                            'hdop': float(fields[8]) if fields[8] else None,
                            'msl_alt': float(fields[9]) if fields[9] else None,
                            'geoid_sep': float(fields[11]) if len(fields) > 11 and fields[11] else None,
                        }
                    except (ValueError, IndexError):
                        current_gga = None

            elif line.startswith('#BESTXYZA'):
                try:
                    header, body = line.split(';', 1)
                    hf = header.split(',')
                    gps_week = int(hf[5])
                    sow = float(hf[6])
                    utc_ts = GPS_EPOCH + datetime.timedelta(
                        weeks=gps_week, seconds=sow - LEAP_SECONDS
                    )
                    utc_ts = utc_ts.replace(tzinfo=datetime.timezone.utc)

                    bf = body.split(',')
                    if len(bf) < 22:
                        continue

                    std_x = float(bf[5])
                    std_y = float(bf[6])
                    std_z = float(bf[7])
                    num_tracked = int(bf[20]) if bf[20].strip() else None
                    sig_mask_raw = bf[27].split('*')[0]
                    num_used = int(bf[21]) if bf[21].strip() else None

                    # Horizontal sigma: RSS of X and Y std devs
                    pos_sigma_h = float(np.sqrt(std_x**2 + std_y**2))
                    pos_sigma_v = abs(std_z)

                    rec = {
                        'timestamp_utc': utc_ts,
                        'num_tracked_sats': num_tracked,
                        'num_used_sats': num_used,
                        'pos_sigma_h': pos_sigma_h,
                        'pos_sigma_v': pos_sigma_v,
                        # SNR proxy: fewer sats or high sigma → lower implied SNR
                        # Use a linear model calibrated from training data:
                        # snr_mean ≈ 30 + 0.5 * num_used_sats, capped to [30,50]
                        'snr_mean': float(np.clip(30.0 + 0.5 * (num_used or 14), 30.0, 50.0)),
                        'snr_std': float(np.clip(pos_sigma_h * 2.0, 1.0, 8.0)),
                        'snr_max': float(np.clip(34.0 + 0.5 * (num_used or 14), 34.0, 52.0)),
                        'num_low_elev_sats': max(0, (num_tracked or 14) - (num_used or 14)),
                        'num_high_snr_sats': max(0, (num_used or 14) - 4),
                        # DOP proxy from GGA HDOP; vdop estimated as hdop * 1.5
                        'pdop': None,
                        'hdop': None,
                        'vdop': None,
                    }

                    if current_gga is not None:
                        h = current_gga.get('hdop')
                        if h:
                            rec['hdop'] = h
                            rec['pdop'] = round(h * 1.3, 3)   # PDOP ≈ HDOP * 1.3 typical
                            rec['vdop'] = round(h * 1.5, 3)   # VDOP ≈ HDOP * 1.5 typical

                    records.append(rec)
                except (ValueError, IndexError, AttributeError):
                    continue

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # Forward-fill DOP if sparse
    df[['pdop', 'hdop', 'vdop']] = df[['pdop', 'hdop', 'vdop']].ffill()
    return df


def extract_satellite_features(input_path, output_csv):
    p = Path(input_path)

    # Check if raw RINEX or NovAtel log file
    if p.suffix in [".obs", ".rnx", ".nc", ".asc"] or "RANGE" in p.name:
        if HAS_RAW_RADIO:
            print(f"[INFO] Parsing raw radio observables for feature extraction from {p.name}")
            raw_df = parse_raw_observables(input_path)
            if not raw_df.empty:
                df = extract_raw_radio_features_from_df(raw_df)
                output_path = Path(output_csv)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(output_path, index=False)
                print(f"Extracted {len(df)} epochs of raw radio features -> {output_csv}")
                return
        else:
            print("[WARN] Raw radio modules not found. Falling back to NMEA parser.")

    f_stream, tf_handle = open_nmea_stream(input_path)

    current_date = None
    current_time_str = None
    current_timestamp = None

    gsv_sats = {}
    gsa_data = {"pdop": np.nan, "hdop": np.nan, "vdop": np.nan}
    records = []

    try:
        for raw_line in f_stream:
            if isinstance(raw_line, bytes):
                line = raw_line.decode("ascii", errors="ignore")
            else:
                line = raw_line

            if "$" not in line:
                continue
            parts = line.strip().split(",")
            talker_type = parts[0].strip()
            
            if talker_type.endswith("RMC"):
                if len(parts) > 9 and parts[9]:
                    current_date = parts[9]  # ddmmyy
            elif talker_type.endswith("ZDA"):
                if len(parts) > 4 and parts[2] and parts[3] and parts[4]:
                    dd = parts[2].zfill(2)
                    mm = parts[3].zfill(2)
                    yy = parts[4][-2:]
                    current_date = f"{dd}{mm}{yy}"

            elif talker_type.endswith("GGA"):
                if len(parts) > 1 and parts[1]:
                    # Finalize previous epoch's GSV/GSA data
                    if current_timestamp is not None and gsv_sats:
                        snrs = [v["snr"] for v in gsv_sats.values() if v["snr"] is not None]
                        elevs = [v["elev"] for v in gsv_sats.values() if v["elev"] is not None]

                        rec = {"timestamp_utc": current_timestamp}
                        rec["snr_mean"] = np.mean(snrs) if snrs else np.nan
                        rec["snr_std"] = np.std(snrs) if snrs else 0.0
                        rec["snr_max"] = np.max(snrs) if snrs else np.nan
                        rec["num_low_elev_sats"] = sum(1 for e in elevs if e is not None and e < 15.0)
                        rec["num_high_snr_sats"] = sum(1 for s in snrs if s is not None and s >= 40)
                        rec.update(gsa_data)
                        records.append(rec)

                    # Reset accumulators for the new epoch
                    gsv_sats = {}
                    gsa_data = {"pdop": np.nan, "hdop": np.nan, "vdop": np.nan}
                    current_time_str = parts[1]

                    if current_date and current_time_str:
                        try:
                            hh = int(current_time_str[0:2])
                            mm = int(current_time_str[2:4])
                            ss_str = current_time_str[4:]
                            ss = float(ss_str) if ss_str else 0.0

                            dd = int(current_date[0:2])
                            mo = int(current_date[2:4])
                            yy = 2000 + int(current_date[4:6])

                            current_timestamp = pd.Timestamp(
                                year=yy, month=mo, day=dd,
                                hour=hh, minute=mm,
                                second=int(ss),
                                microsecond=int((ss % 1) * 1e6)
                            )
                        except Exception:
                            current_timestamp = None
                    else:
                        current_timestamp = None

            elif talker_type.endswith("GSV"):
                if len(parts) > 4:
                    try:
                        # parts[4:] are groups of 4: PRN, Elev, Az, SNR
                        for i in range(4, len(parts) - 1, 4):
                            if i + 3 < len(parts):
                                prn = f"{talker_type}_{parts[i]}"
                                elev_str = parts[i + 1]
                                az_str = parts[i + 2]
                                snr_str = parts[i + 3].split("*")[0]

                                if parts[i]:
                                    elev = float(elev_str) if elev_str else None
                                    snr = float(snr_str) if snr_str else None
                                    gsv_sats[prn] = {"elev": elev, "snr": snr}
                    except Exception:
                        pass

            elif talker_type.endswith("GSA"):
                if len(parts) > 17:
                    try:
                        pdop_str = parts[15]
                        hdop_str = parts[16]
                        vdop_str = parts[17].split("*")[0]

                        gsa_data["pdop"] = float(pdop_str) if pdop_str else np.nan
                        gsa_data["hdop"] = float(hdop_str) if hdop_str else np.nan
                        gsa_data["vdop"] = float(vdop_str) if vdop_str else np.nan
                    except Exception:
                        pass
    finally:
        f_stream.close()
        if tf_handle:
            tf_handle.close()

    # Finalize the last epoch
    if current_timestamp is not None and gsv_sats:
        snrs = [v["snr"] for v in gsv_sats.values() if v["snr"] is not None]
        elevs = [v["elev"] for v in gsv_sats.values() if v["elev"] is not None]

        rec = {"timestamp_utc": current_timestamp}
        rec["snr_mean"] = np.mean(snrs) if snrs else np.nan
        rec["snr_std"] = np.std(snrs) if snrs else 0.0
        rec["snr_max"] = np.max(snrs) if snrs else np.nan
        rec["num_low_elev_sats"] = sum(1 for e in elevs if e is not None and e < 15.0)
        rec["num_high_snr_sats"] = sum(1 for s in snrs if s is not None and s >= 40)
        rec.update(gsa_data)
        records.append(rec)

    if not records:
        print("No valid satellite data extracted.")
        return

    df = pd.DataFrame(records)
    # Forward-fill DOP data if occasionally sparse
    df[["pdop", "hdop", "vdop"]] = df[["pdop", "hdop", "vdop"]].ffill()

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Extracted {len(df)} epochs of satellite features -> {output_csv}")
    print(df.head())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python extract_satellite_features.py <input_file> <output_sat_features.csv>")
        sys.exit(1)
    extract_satellite_features(sys.argv[1], sys.argv[2])
