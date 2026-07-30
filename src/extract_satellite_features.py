"""
extract_satellite_features.py

Extracts satellite-level signal quality, carrier phase stability, Doppler innovations,
and geometry features from raw NMEA or RINEX / raw observable logs.

Features extracted per epoch:
- snr_mean, snr_std, snr_max: Signal strength statistics across visible satellites
- num_low_elev_sats: Count of sats < 15° (prone to multipath/tropospheric delay)
- num_high_snr_sats: Count of sats with SNR >= 40 (strong line-of-sight)
- pdop, hdop, vdop: Full geometric dilution of precision from GSA sentences
- doppler_residual_mean, doppler_residual_max: Doppler consistency across visible channels
- num_multipath_rejected: Count of satellites flagged as NLOS specular reflections
- hatch_smoothing_gain_mean: Carrier phase smoothing correction magnitude
- cycle_slip_count: Total cycle slips occurring across satellites in current epoch

Usage:
    python extract_satellite_features.py <input_file> <output_sat_features.csv>
"""

import sys
import tarfile
from pathlib import Path
import pandas as pd
import numpy as np

# Import raw radio modules
try:
    from parse_raw_observables import parse_raw_observables
    from hatch_filter import apply_hatch_filter_to_dataframe
    from doppler_multipath_filter import filter_doppler_multipath
    HAS_RAW_RADIO = True
except ImportError:
    HAS_RAW_RADIO = False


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
