"""
src/parse_raw_observables.py

Raw GNSS observables parser supporting RINEX 2.x/3.x observation files (.obs, .rnx, .nc)
and NovAtel RANGE/RANGECMP logs.

Extracts epoch-by-epoch per-satellite observables:
- Pseudorange (P / C1 / C2 / C5) [meters]
- Carrier Phase (L1 / L2 / L5) [cycles]
- Doppler Shift (D1 / D2 / D5) [Hz]
- Carrier-to-Noise Ratio (S1 / S2 / S5) [dB-Hz]

Usage:
    python src/parse_raw_observables.py <input_obs_or_log> <output_csv>
"""

import sys
import os
import datetime
from pathlib import Path
import pandas as pd
import numpy as np

# Try importing georinex if available
try:
    import georinex as gr
    HAS_GEORINEX = True
except ImportError:
    HAS_GEORINEX = False


def parse_rinex_ascii_fallback(filepath):
    """
    Fallback ASCII parser for RINEX 2.x observation files.
    Parses headers and extracts epoch timestamp, PRN, C1, L1, D1, S1 metrics.
    """
    records = []
    obs_types = []
    
    with open(filepath, "r", errors="ignore") as f:
        in_header = True
        for line in f:
            if in_header:
                if "# / TYPES OF OBSERV" in line:
                    parts = line.split()
                    num_obs = int(parts[0])
                    types_in_line = parts[1:1+num_obs]
                    obs_types.extend(types_in_line)
                elif "END OF HEADER" in line:
                    in_header = False
                continue

            # Epoch Header line in RINEX 2 (YY MM DD HH MM SS.sssssss Flag NumSats)
            if line.startswith(" ") or line.startswith("1") or line.startswith("2") or line.startswith("0"):
                try:
                    parts = line.strip().split()
                    if len(parts) >= 8 and len(parts[0]) == 2:  # Year 2 digits
                        yy = int(parts[0])
                        year = 2000 + yy if yy < 80 else 1900 + yy
                        month = int(parts[1])
                        day = int(parts[2])
                        hour = int(parts[3])
                        minute = int(parts[4])
                        second = float(parts[5])
                        epoch_flag = int(parts[6])
                        num_sats = int(parts[7])

                        if epoch_flag not in (0, 1):  # 0: OK, 1: power failure
                            continue

                        timestamp = pd.Timestamp(
                            year=year, month=month, day=day,
                            hour=hour, minute=minute,
                            second=int(second),
                            microsecond=int((second % 1) * 1e6),
                            tz="UTC"
                        )

                        # Extract PRNs listed in epoch line or next lines
                        sats = parts[8:]
                        while len(sats) < num_sats:
                            next_line = next(f, None)
                            if not next_line:
                                break
                            sats.extend(next_line.strip().split())

                        # Parse observation data lines per satellite
                        for prn in sats[:num_sats]:
                            obs_line = next(f, None)
                            if not obs_line:
                                break
                            
                            rec = {"timestamp_utc": timestamp, "prn": prn}
                            # RINEX 2 format has 5 fields of width 16 per line
                            for idx, obs_t in enumerate(obs_types):
                                line_offset = (idx % 5) * 16
                                if idx > 0 and idx % 5 == 0:
                                    obs_line = next(f, None)
                                    if not obs_line:
                                        break
                                if obs_line and len(obs_line) > line_offset:
                                    val_str = obs_line[line_offset:line_offset+14].strip()
                                    if val_str:
                                        try:
                                            rec[obs_t] = float(val_str)
                                        except ValueError:
                                            rec[obs_t] = np.nan
                            records.append(rec)
                except Exception:
                    continue

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def parse_rinex_file(filepath):
    """
    Parses RINEX 2/3 observation files into a flat pandas DataFrame.
    """
    filepath = Path(filepath)
    if HAS_GEORINEX:
        try:
            obs = gr.load(filepath)
            df = obs.to_dataframe().reset_index()
            # Rename georinex time column to timestamp_utc
            if "time" in df.columns:
                df = df.rename(columns={"time": "timestamp_utc"})
            if "sv" in df.columns:
                df = df.rename(columns={"sv": "prn"})
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
            return df.dropna(how="all", subset=[c for c in df.columns if c not in ["timestamp_utc", "prn"]])
        except Exception as e:
            print(f"[WARN] georinex failed for {filepath.name}: {e}. Falling back to ASCII parser.")

    return parse_rinex_ascii_fallback(filepath)


def parse_novatel_range_ascii(filepath):
    """
    Parses NovAtel #RANGEA / #RANGECMPA ASCII logs.
    Format: #RANGEA,HEADER;num_obs,prn,glofreq,psr,psr_std,adr,adr_std,dopp,c_no,locktime,...
    """
    records = []
    GPS_EPOCH = datetime.datetime(1980, 1, 6, 0, 0, 0, tzinfo=datetime.timezone.utc)
    LEAP_SECONDS = 18

    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("#RANGEA") or line.startswith("#RANGECMPA"):
                try:
                    header, body = line.strip().split(";", 1)
                    h_fields = header.split(",")
                    week = int(h_fields[5])
                    sec_of_week = float(h_fields[6])
                    
                    timestamp = GPS_EPOCH + datetime.timedelta(weeks=week, seconds=sec_of_week - LEAP_SECONDS)
                    b_fields = body.split(",")
                    num_obs = int(b_fields[0])
                    
                    idx = 1
                    for _ in range(num_obs):
                        if idx + 9 >= len(b_fields):
                            break
                        prn = f"G{b_fields[idx]}"
                        psr = float(b_fields[idx+2])      # Pseudorange
                        psr_std = float(b_fields[idx+3])
                        adr = float(b_fields[idx+4])      # Accumulated Doppler Range (Carrier Phase cycles)
                        adr_std = float(b_fields[idx+5])
                        dopp = float(b_fields[idx+6])     # Doppler shift Hz
                        c_no = float(b_fields[idx+7])     # C/N0 dB-Hz
                        
                        records.append({
                            "timestamp_utc": timestamp,
                            "prn": prn,
                            "pseudorange_m": psr,
                            "pseudorange_std": psr_std,
                            "carrier_phase_cycles": adr,
                            "carrier_phase_std": adr_std,
                            "doppler_hz": dopp,
                            "snr_dbhz": c_no
                        })
                        idx += 10
                except Exception:
                    continue

    return pd.DataFrame(records)


def parse_raw_observables(input_path):
    """
    Auto-detects file format and parses raw observables into standardized DataFrame.
    Standard Output Columns:
      - timestamp_utc
      - prn
      - pseudorange_m (C1/P1/P2/C5)
      - carrier_phase_cycles (L1/L2/L5)
      - doppler_hz (D1/D2/D5)
      - snr_dbhz (S1/S2/S5)
    """
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input raw file not found: {input_path}")

    # Check for NovAtel ASCII header
    with open(input_path, "r", errors="ignore") as f:
        first_lines = [f.readline() for _ in range(10)]
    
    if any("#RANGE" in line for line in first_lines):
        print(f"[INFO] Detected NovAtel RANGE ASCII format for {p.name}")
        df = parse_novatel_range_ascii(input_path)
    else:
        print(f"[INFO] Detected RINEX observation format for {p.name}")
        df = parse_rinex_file(input_path)
        
        # Standardize RINEX column names
        col_map = {}
        for col in df.columns:
            if col in ["C1", "P1", "C1C", "C1W", "C2C", "C5Q"]:
                col_map[col] = "pseudorange_m"
            elif col in ["L1", "L1C", "L2C", "L5Q"]:
                col_map[col] = "carrier_phase_cycles"
            elif col in ["D1", "D1C", "D2C", "D5Q"]:
                col_map[col] = "doppler_hz"
            elif col in ["S1", "S1C", "S2C", "S5Q"]:
                col_map[col] = "snr_dbhz"
        df = df.rename(columns=col_map)

    if df.empty:
        print(f"[WARN] No observable records extracted from {p.name}")
        return df

    # Standardize column set
    expected_cols = ["timestamp_utc", "prn", "pseudorange_m", "carrier_phase_cycles", "doppler_hz", "snr_dbhz"]
    for c in expected_cols:
        if c not in df.columns:
            df[c] = np.nan

    return df[expected_cols].sort_values(["timestamp_utc", "prn"]).reset_index(drop=True)


def main(input_path, output_path):
    df = parse_raw_observables(input_path)
    if not df.empty:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)
        print(f"[SUCCESS] Parsed {len(df)} raw observable records -> {output_path}")
        print(df.head())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python parse_raw_observables.py <input_raw_file> <output_csv>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
