"""
verify_step3_lodo_cv.py

Step 3 verification script:
Re-runs LODO cross-validation from scratch on 3 benchmark rounds.
Prints raw per-round metrics (SPP, B2B, L5, Stage 1 Physics, Stage 2 ML) for each round,
plus epoch-weighted overall RMS.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from pyproj import Geod

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_fusion_model import load_round, fit_predict, local_enu_to_latlon, FEATURE_COLUMNS

GEOD = Geod(ellps="WGS84")


def horiz_dist(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def calc_rms(arr):
    return np.sqrt(np.mean(np.square(arr)))


def main():
    print("=== STEP 3: LODO CROSS-VALIDATION FROM SCRATCH ===")

    base_dir = PROJECT_DIR / "data" / "processed"
    round_paths = {
        1: (base_dir / "Round1 1026-1035" / "round1_fusion_dataset.csv",
            base_dir / "Round1 1026-1035" / "round1_baseline_error.csv"),
        2: (base_dir / "Round2 1049-1057" / "round2_fusion_dataset.csv",
            base_dir / "Round2 1049-1057" / "round2_baseline_error.csv"),
        3: (base_dir / "Round3 1105-1111" / "round3_fusion_dataset.csv",
            base_dir / "Round3 1105-1111" / "round3_baseline_error.csv"),
    }

    rounds = {}
    for idx, (f_csv, b_csv) in round_paths.items():
        print(f"Loading Round {idx}...")
        rounds[idx] = load_round(str(f_csv), str(b_csv))

    results = []

    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx].copy()
        n_epochs = len(test_df)

        # Fit East, North, Up Stage 2 ML models
        preds = {}
        for target_col, key in [("target_east_m", "east"), ("target_north_m", "north"), ("target_up_m", "up")]:
            preds[key], _ = fit_predict(train_df, test_df, target_col)

        c_lat, c_lon, c_height = local_enu_to_latlon(
            preds["east"], preds["north"], preds["up"],
            test_df["weighted_lat"].to_numpy(),
            test_df["weighted_lon"].to_numpy(),
            test_df["weighted_height"].to_numpy(),
        )

        t_lat = test_df["truth_lat"].to_numpy()
        t_lon = test_df["truth_lon"].to_numpy()
        t_h = test_df["truth_height"].to_numpy()

        # Compute per-epoch horizontal errors
        err_spp_h = np.array([horiz_dist(test_df["spp_lat"].iloc[i], test_df["spp_lon"].iloc[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_b2b_h = np.array([horiz_dist(test_df["b2b_lat"].iloc[i], test_df["b2b_lon"].iloc[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_l5_h  = np.array([horiz_dist(test_df["l5_lat"].iloc[i], test_df["l5_lon"].iloc[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_s1_h  = test_df["weighted_horizontal_error_m"].to_numpy()
        err_s2_h  = np.array([horiz_dist(c_lat[i], c_lon[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])

        # Compute per-epoch vertical errors
        err_spp_v = np.abs(test_df["spp_height"].to_numpy() - t_h)
        err_b2b_v = np.abs(test_df["b2b_height"].to_numpy() - t_h)
        err_l5_v  = np.abs(test_df["l5_height"].to_numpy() - t_h)
        err_s1_v  = test_df["weighted_vertical_error_m"].to_numpy()
        err_s2_v  = np.abs(c_height - t_h)

        res = {
            "round": test_idx,
            "n_epochs": n_epochs,
            "err_spp_h": err_spp_h, "err_b2b_h": err_b2b_h, "err_l5_h": err_l5_h, "err_s1_h": err_s1_h, "err_s2_h": err_s2_h,
            "err_spp_v": err_spp_v, "err_b2b_v": err_b2b_v, "err_l5_v": err_l5_v, "err_s1_v": err_s1_v, "err_s2_v": err_s2_v,
        }
        results.append(res)

        print(f"\n==================== ROUND {test_idx} (N={n_epochs} epochs) ====================")
        print(f"METHOD               HORIZONTAL (Mean / RMS)      VERTICAL (Mean / RMS)")
        print(f"SPP Baseline:        {err_spp_h.mean():.3f} m / {calc_rms(err_spp_h):.3f} m      {err_spp_v.mean():.3f} m / {calc_rms(err_spp_v):.3f} m")
        print(f"B2B Baseline:        {err_b2b_h.mean():.3f} m / {calc_rms(err_b2b_h):.3f} m      {err_b2b_v.mean():.3f} m / {calc_rms(err_b2b_v):.3f} m")
        print(f"L5 Baseline:         {err_l5_h.mean():.3f} m / {calc_rms(err_l5_h):.3f} m      {err_l5_v.mean():.3f} m / {calc_rms(err_l5_v):.3f} m")
        print(f"Stage 1 Physics:     {err_s1_h.mean():.3f} m / {calc_rms(err_s1_h):.3f} m      {err_s1_v.mean():.3f} m / {calc_rms(err_s1_v):.3f} m")
        print(f"Stage 2 ML:          {err_s2_h.mean():.3f} m / {calc_rms(err_s2_h):.3f} m      {err_s2_v.mean():.3f} m / {calc_rms(err_s2_v):.3f} m")

    # Pooled weighted RMS across all 3 rounds
    all_spp_h = np.concatenate([r["err_spp_h"] for r in results])
    all_b2b_h = np.concatenate([r["err_b2b_h"] for r in results])
    all_l5_h  = np.concatenate([r["err_l5_h"]  for r in results])
    all_s1_h  = np.concatenate([r["err_s1_h"]  for r in results])
    all_s2_h  = np.concatenate([r["err_s2_h"]  for r in results])

    all_spp_v = np.concatenate([r["err_spp_v"] for r in results])
    all_b2b_v = np.concatenate([r["err_b2b_v"] for r in results])
    all_l5_v  = np.concatenate([r["err_l5_v"]  for r in results])
    all_s1_v  = np.concatenate([r["err_s1_v"]  for r in results])
    all_s2_v  = np.concatenate([r["err_s2_v"]  for r in results])

    total_epochs = sum([r["n_epochs"] for r in results])

    print(f"\n==================== OVERALL POOLED LODO CV (Total Epochs N={total_epochs}) ====================")
    print(f"METHOD               HORIZONTAL RMS               VERTICAL RMS")
    print(f"SPP Baseline:        {calc_rms(all_spp_h):.3f} m                     {calc_rms(all_spp_v):.3f} m")
    print(f"B2B Baseline:        {calc_rms(all_b2b_h):.3f} m                     {calc_rms(all_b2b_v):.3f} m")
    print(f"L5 Baseline:         {calc_rms(all_l5_h):.3f} m                     {calc_rms(all_l5_v):.3f} m")
    print(f"Stage 1 Physics:     {calc_rms(all_s1_h):.3f} m                     {calc_rms(all_s1_v):.3f} m")
    print(f"Stage 2 ML:          {calc_rms(all_s2_h):.3f} m                     {calc_rms(all_s2_v):.3f} m")


if __name__ == "__main__":
    main()
