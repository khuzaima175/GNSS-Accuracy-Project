"""
Batch-parses every raw GNSS log file across all rounds into clean CSVs.

Expects a folder structure like:
    data/raw/
        Round1 1026-1035/
            1st_162_B2B/.../*.nmea
            1st_164_L5/*.sol
            1st_NRTK/*.gps
            1st_SPP/...
        Round2 .../
        Round3 .../

Walks every round folder, finds candidate log files by extension
(.nmea, .gps, .sol, .log), tries to parse each one, and writes a clean CSV
to a mirrored path under data/processed/, e.g.:
    data/raw/Round1 1026-1035/1st_NRTK/foo.gps
      -> data/processed/Round1 1026-1035/1st_NRTK/foo.csv

Files that fail to parse (wrong format, binary, empty) are skipped with a
warning, not silently ignored.

Usage:
    python batch_parse.py <raw_data_root> <processed_output_root>

Example:
    python batch_parse.py data/raw data/processed
"""

import sys
import os
from pathlib import Path

from parse_gnss_log import parse_file

CANDIDATE_EXTENSIONS = {".nmea", ".gps", ".sol", ".log", ""}  # "" catches extensionless SPP logs


def find_candidate_files(root):
    """Recursively find files with extensions likely to be GNSS text logs."""
    root = Path(root)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in CANDIDATE_EXTENSIONS:
            yield path


def batch_parse(raw_root, processed_root):
    raw_root = Path(raw_root)
    processed_root = Path(processed_root)

    results = []  # (input_path, status, n_records, output_path)

    for filepath in find_candidate_files(raw_root):
        rel_path = filepath.relative_to(raw_root)
        out_path = processed_root / rel_path.with_suffix(".csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            df, fmt = parse_file(str(filepath))
        except Exception as e:
            print(f"[FAIL]  {rel_path}  ({e})")
            results.append((str(rel_path), "error", 0, None))
            continue

        if df is None or len(df) == 0:
            print(f"[EMPTY] {rel_path}  — no records parsed, skipped")
            results.append((str(rel_path), "empty", 0, None))
            continue

        df.to_csv(out_path, index=False)
        print(f"[OK]    {rel_path}  -> {out_path}  ({len(df)} rows, {fmt})")
        results.append((str(rel_path), "ok", len(df), str(out_path)))

    # Summary
    ok = sum(1 for r in results if r[1] == "ok")
    empty = sum(1 for r in results if r[1] == "empty")
    error = sum(1 for r in results if r[1] == "error")
    print()
    print(f"Done. {ok} parsed, {empty} empty/skipped, {error} errors, {len(results)} total files scanned.")

    return results


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python batch_parse.py <raw_data_root> <processed_output_root>")
        sys.exit(1)
    batch_parse(sys.argv[1], sys.argv[2])
