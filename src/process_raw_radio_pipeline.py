"""
src/process_raw_radio_pipeline.py

Complete Batch Pipeline for Raw Radio Observables (Carrier Phase & Doppler).

Process flow per raw log file:
1. Parse Raw Observables -> Extract (P, Phi, D, S) per satellite per epoch.
2. Apply Doppler Multipath Rejection -> Flag NLOS specular reflections.
3. Apply Hatch Carrier-Phase Filter -> Compute smoothed pseudorange & noise metrics.
4. Extract Satellite Features -> Aggregate epoch-level Doppler & Phase features for AI model.
5. Export clean datasets to output directory.

Usage:
    python src/process_raw_radio_pipeline.py <input_raw_file_or_dir> <output_dir>
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

from parse_raw_observables import parse_raw_observables
from hatch_filter import apply_hatch_filter_to_dataframe
from doppler_multipath_filter import filter_doppler_multipath
from extract_satellite_features import extract_raw_radio_features_from_df


def process_single_raw_file(raw_file_path, output_dir):
    p = Path(raw_file_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    stem = p.stem.replace(".tar", "")
    obs_csv = out_dir / f"{stem}_raw_observables.csv"
    sat_feat_csv = out_dir / f"{stem}_sat_features.csv"
    
    print(f"\n{'='*70}")
    print(f" Processing Raw Radio File: {p.name}")
    print(f"{'='*70}")
    
    # 1. Parse Raw Observables
    raw_df = parse_raw_observables(p)
    if raw_df.empty:
        print(f" [WARN] No observables extracted from {p.name}")
        return None, None
        
    print(f" -> Extracted {len(raw_df)} raw satellite-epoch observations across {raw_df['prn'].nunique()} PRNs.")
    
    # 2. Doppler Multipath Rejection
    raw_df = filter_doppler_multipath(raw_df, velocity_threshold_ms=2.5)
    nlos_count = raw_df["is_multipath_nlos"].sum()
    print(f" -> Doppler Filter: Flagged {nlos_count} specular multipath reflections.")
    
    # 3. Hatch Carrier Phase Smoothing
    raw_df = apply_hatch_filter_to_dataframe(raw_df, m_max=100)
    avg_gain = raw_df["hatch_smoothing_gain_m"].mean()
    slips = raw_df["cycle_slip_flag"].sum()
    print(f" -> Hatch Filter: Smoothed pseudoranges (mean correction: {avg_gain:.3f} m, cycle slips: {slips}).")
    
    # Save raw observables CSV
    raw_df.to_csv(obs_csv, index=False)
    print(f" -> Saved raw observables DataFrame: {obs_csv}")
    
    # 4. Extract Epoch-level Satellite Features for ML
    sat_df = extract_raw_radio_features_from_df(raw_df)
    sat_df.to_csv(sat_feat_csv, index=False)
    print(f" -> Saved satellite ML features ({len(sat_df)} epochs): {sat_feat_csv}")
    
    return obs_csv, sat_feat_csv


def process_directory(input_dir, output_dir):
    in_dir = Path(input_dir)
    valid_exts = [".obs", ".rnx", ".nc", ".asc"]
    
    files = [f for f in in_dir.rglob("*") if f.is_file() and (f.suffix in valid_exts or "RANGE" in f.name)]
    
    if not files:
        print(f"No raw RINEX or NovAtel RANGE log files found under {input_dir}")
        return
        
    print(f"Found {len(files)} raw radio log files in {input_dir}")
    for f in files:
        process_single_raw_file(f, output_dir)


def main():
    if len(sys.argv) not in (2, 3):
        print("Usage: python src/process_raw_radio_pipeline.py <input_raw_file_or_dir> [output_dir]")
        sys.exit(1)
        
    target = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) == 3 else Path("data/processed/raw_radio")
    
    if target.is_file():
        process_single_raw_file(target, out_dir)
    elif target.is_dir():
        process_directory(target, out_dir)
    else:
        print(f"Target path not found: {target}")


if __name__ == "__main__":
    main()
