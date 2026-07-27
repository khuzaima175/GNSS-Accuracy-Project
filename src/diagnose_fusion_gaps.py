"""
diagnose_fusion_gaps.py

Standalone diagnostic — does NOT modify build_fusion_dataset.py.

Purpose: when build_fusion_dataset.py reports an unusually high drop count
for a round (e.g. Round 2's 226/594 ~= 38%), this script tells you WHERE
those drops happen in time and WHICH stream (B2B, L5, or NRTK) is missing,
so you can tell "session start/end mismatch" (harmless) apart from
"mid-drive dropout" (a real signal event worth knowing about).

Usage:
    python diagnose_fusion_gaps.py <spp_csv> <b2b_csv> <l5_csv> <nrtk_csv> [tolerance_seconds]
"""

import sys
import pandas as pd

from build_fusion_dataset import load_source, nearest_merge


def diagnose(spp_csv, b2b_csv, l5_csv, nrtk_csv, tolerance_seconds=1.0):
    spp  = load_source(spp_csv,  "spp")
    b2b  = load_source(b2b_csv,  "b2b")
    l5   = load_source(l5_csv,   "l5")
    nrtk = load_source(nrtk_csv, "truth")

    if "truth_fix_quality" in nrtk.columns:
        nrtk = nrtk[nrtk["truth_fix_quality"] == 4]

    merged = nearest_merge(spp,    b2b,  "b2b",   tolerance_seconds)
    merged = nearest_merge(merged, l5,   "l5",    tolerance_seconds)
    merged = nearest_merge(merged, nrtk, "truth", tolerance_seconds)

    merged["missing_b2b"]   = merged["b2b_lat"].isna()
    merged["missing_l5"]    = merged["l5_lat"].isna()
    merged["missing_truth"] = merged["truth_lat"].isna()
    merged["any_missing"]   = merged[["missing_b2b", "missing_l5", "missing_truth"]].any(axis=1)

    total     = len(merged)
    n_missing = merged["any_missing"].sum()
    print(f"Total SPP anchor epochs : {total}")
    print(f"Epochs with >=1 missing stream: {n_missing} ({100*n_missing/total:.1f}%)")
    print(f"  missing B2B  (alone or with others): {merged['missing_b2b'].sum()}")
    print(f"  missing L5   (alone or with others): {merged['missing_l5'].sum()}")
    print(f"  missing NRTK (alone or with others): {merged['missing_truth'].sum()}")
    print()

    # --- Where in time do the gaps fall? Session start / middle / end ---
    session_start  = merged["timestamp_utc"].min()
    session_end    = merged["timestamp_utc"].max()
    session_len    = (session_end - session_start).total_seconds()

    missing_rows = merged[merged["any_missing"]]
    if len(missing_rows):
        rel_time = (missing_rows["timestamp_utc"] - session_start).dt.total_seconds() / session_len
        early  = (rel_time < 0.1).sum()
        late   = (rel_time > 0.9).sum()
        middle = len(rel_time) - early - late

        print(f"Session length : {session_len:.0f}s  ({session_start} to {session_end})")
        print(f"Of {len(missing_rows)} missing epochs:")
        print(f"  in first 10% of session  : {early}")
        print(f"  in last  10% of session  : {late}")
        print(f"  scattered in the middle  : {middle}")
        print()

        if middle > (early + late):
            print(">> VERDICT: Gaps are MOSTLY scattered mid-session, not at the edges.")
            print(">> This suggests a real intermittent dropout in B2B/L5, not just")
            print(">> a late-starting or early-ending recording. Worth flagging as")
            print(">> a possible signal event (similar in kind to the Round 3 PPP issue).")
        else:
            print(">> VERDICT: Gaps are MOSTLY at the start/end of the session.")
            print(">> This looks like a simple recording-window mismatch (one stream")
            print(">> started later or ended earlier) rather than a mid-drive dropout.")
        print()

        # Largest contiguous run: find consecutive missing timestamps (gap < 5s)
        ts_missing   = missing_rows["timestamp_utc"].sort_values().reset_index(drop=True)
        inter_gaps   = ts_missing.diff().dt.total_seconds().fillna(0)
        run_id       = (inter_gaps > 5).cumsum()          # new run every gap > 5s
        run_lengths  = run_id.value_counts().sort_index()
        longest_run  = run_lengths.max()
        n_runs       = len(run_lengths)
        print(f"Contiguous missing-epoch runs (gap > 5s = new run): {n_runs} run(s)")
        print(f"Longest single run: {longest_run} consecutive missing epochs")
        print()

        print("First 5 missing epochs:")
        print(missing_rows[["timestamp_utc", "missing_b2b", "missing_l5", "missing_truth"]].head().to_string(index=False))
        print()
        print("Last 5 missing epochs:")
        print(missing_rows[["timestamp_utc", "missing_b2b", "missing_l5", "missing_truth"]].tail().to_string(index=False))
    else:
        print("No missing epochs found — nothing to diagnose.")

    return merged


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        print("Usage: python diagnose_fusion_gaps.py <spp_csv> <b2b_csv> <l5_csv> <nrtk_csv> [tolerance_seconds]")
        sys.exit(1)
    tol = float(sys.argv[5]) if len(sys.argv) == 6 else 1.0
    diagnose(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], tol)
