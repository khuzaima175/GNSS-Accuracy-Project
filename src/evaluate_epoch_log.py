"""
evaluate_epoch_log.py

Produces a clean per-epoch error log CSV with Horizontal, Vertical, and 3D errors
for all methods vs NRTK ground truth (reference standard = 0.0m).

Outputs:
  data/processed/Round1 .../round1_epoch_full_log.csv
  data/processed/Round2 .../round2_epoch_full_log.csv
  data/processed/Round3 .../round3_epoch_full_log.csv
  results/all_rounds_epoch_full_log.csv
  results/epoch_evaluation_summary.csv

Usage:
    python src/evaluate_epoch_log.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def h_dist(lat1, lon1, lat2, lon2):
    """WGS84 geodesic distance in metres."""
    _, _, d = GEOD.inv(lon1, lat1, lon2, lat2)
    return d


def h_dist_vec(lats1, lons1, lats2, lons2):
    return np.array([
        h_dist(a, b, c, d)
        for a, b, c, d in zip(lats1, lons1, lats2, lons2)
    ])


def process_round(round_num, round_dir):
    hybrid_csv = round_dir / f"round{round_num}_hybrid_error.csv"
    kalman_csv = round_dir / f"round{round_num}_kalman_adaptive_error.csv"

    if not hybrid_csv.exists():
        print(f"[SKIP] round{round_num}_hybrid_error.csv not found in {round_dir}")
        return None

    df = pd.read_csv(hybrid_csv, parse_dates=["timestamp_utc"])

    # Bring in Kalman position if available
    if kalman_csv.exists():
        dk = pd.read_csv(
            kalman_csv,
            parse_dates=["timestamp_utc"],
            usecols=["timestamp_utc", "kalman_adaptive_lat", "kalman_adaptive_lon", "kalman_adaptive_height"],
        )
        df = df.merge(dk, on="timestamp_utc", how="left")

    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    truth_lat = df["truth_lat"].to_numpy()
    truth_lon = df["truth_lon"].to_numpy()
    truth_height = df["truth_height"].to_numpy()

    # --- Build slim error log dataframe ---
    out = pd.DataFrame()
    out["timestamp_utc"] = df["timestamp_utc"]
    out["round"] = round_num
    out["epoch_index"] = df.index + 1

    methods = {
        "spp": ("spp_lat", "spp_lon", "spp_height"),
        "b2b": ("b2b_lat", "b2b_lon", "b2b_height"),
        "l5": ("l5_lat", "l5_lon", "l5_height"),
        "weighted": ("weighted_lat", "weighted_lon", "weighted_height"),
        "model": ("final_lat", "final_lon", "final_height"),
    }

    if "kalman_adaptive_lat" in df.columns:
        methods["kalman"] = ("kalman_adaptive_lat", "kalman_adaptive_lon", "kalman_adaptive_height")

    for key, (lat_col, lon_col, h_col) in methods.items():
        cur_lat = df[lat_col].to_numpy()
        cur_lon = df[lon_col].to_numpy()
        cur_h = df[h_col].to_numpy()

        h_err = h_dist_vec(cur_lat, cur_lon, truth_lat, truth_lon)
        v_err = np.abs(cur_h - truth_height)
        d3_err = np.sqrt(h_err ** 2 + v_err ** 2)

        out[f"{key}_h_err_m"] = h_err
        out[f"{key}_v_err_m"] = v_err
        out[f"{key}_3d_err_m"] = d3_err

    # Ground truth reference (NRTK) is always 0.0
    out["nrtk_h_err_m"] = 0.0
    out["nrtk_v_err_m"] = 0.0
    out["nrtk_3d_err_m"] = 0.0

    out_csv = round_dir / f"round{round_num}_epoch_full_log.csv"
    out.to_csv(out_csv, index=False)
    print(f"Round {round_num}: {len(out)} epochs -> {out_csv}")
    return out


def rms(series):
    s = series.dropna()
    if len(s) == 0:
        return np.nan
    return round(float(np.sqrt((s ** 2).mean())), 4)


def build_summary(all_logs: list) -> pd.DataFrame:
    """Computes RMS Horizontal, Vertical, and 3D errors for each configuration."""
    methods = ["spp", "b2b", "l5", "weighted", "model", "kalman", "nrtk"]
    labels = ["SPP", "PPP-B2b", "L5", "Weighted Baseline", "ML Hybrid Model", "Kalman", "NRTK (ref)"]

    pooled = pd.concat(all_logs, ignore_index=True)

    rows = []
    for key, label in zip(methods, labels):
        h_col = f"{key}_h_err_m"
        v_col = f"{key}_v_err_m"
        d3_col = f"{key}_3d_err_m"

        if h_col not in pooled.columns:
            continue

        r1_log = [l for l in all_logs if l["round"].iloc[0] == 1][0]
        r2_log = [l for l in all_logs if l["round"].iloc[0] == 2][0]
        r3_log = [l for l in all_logs if l["round"].iloc[0] == 3][0]

        rows.append({
            "Configuration": label,
            "Total Epochs": len(pooled),
            "R1 Horiz RMS (m)": rms(r1_log[h_col]),
            "R2 Horiz RMS (m)": rms(r2_log[h_col]),
            "R3 Horiz RMS (m)": rms(r3_log[h_col]),
            "Pooled Horiz RMS (m)": rms(pooled[h_col]),
            "R1 Vert RMS (m)": rms(r1_log[v_col]),
            "R2 Vert RMS (m)": rms(r2_log[v_col]),
            "R3 Vert RMS (m)": rms(r3_log[v_col]),
            "Pooled Vert RMS (m)": rms(pooled[v_col]),
            "R1 3D RMS (m)": rms(r1_log[d3_col]),
            "R2 3D RMS (m)": rms(r2_log[d3_col]),
            "R3 3D RMS (m)": rms(r3_log[d3_col]),
            "Pooled 3D RMS (m)": rms(pooled[d3_col]),
        })

    return pd.DataFrame(rows)


def main():
    processed_root = Path("data/processed")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    all_logs = []
    for r in [1, 2, 3]:
        dirs = list(processed_root.glob(f"Round{r}*"))
        if not dirs:
            print(f"[SKIP] Round {r} directory not found")
            continue
        log = process_round(r, dirs[0])
        if log is not None:
            all_logs.append(log)

    if not all_logs:
        print("[ERROR] No rounds processed.")
        return

    pooled = pd.concat(all_logs, ignore_index=True)
    pooled.to_csv(results_dir / "all_rounds_epoch_full_log.csv", index=False)
    print(f"\nPooled log: {len(pooled)} epochs -> results/all_rounds_epoch_full_log.csv")

    summary = build_summary(all_logs)
    summary.to_csv(results_dir / "epoch_evaluation_summary.csv", index=False)

    print("\n" + "=" * 100)
    print("RMS ERROR SUMMARY (HORIZONTAL, VERTICAL, AND 3D vs NRTK ground truth in metres)")
    print("=" * 100)
    print(summary.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
