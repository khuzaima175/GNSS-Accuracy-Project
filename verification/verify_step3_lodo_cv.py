import argparse
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from pyproj import Geod

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_fusion_model import load_round, local_enu_to_latlon, FEATURE_COLUMNS, HAVE_XGB
from kalman_refine import kalman_filter_track
from kalman_rts_smoother import rts_smooth_track

try:
    from lightgbm import LGBMRegressor
    HAVE_LGBM = True
except ImportError:
    HAVE_LGBM = False

try:
    from xgboost import XGBRegressor
except ImportError:
    pass

from sklearn.ensemble import HistGradientBoostingRegressor

GEOD = Geod(ellps="WGS84")


def horiz_dist(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def calc_rms(arr):
    return np.sqrt(np.mean(np.square(arr)))


def fit_predict_model(train_df, test_df, target_col, model_type="xgboost"):
    X_train = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df[target_col].to_numpy()
    X_test = test_df[FEATURE_COLUMNS].to_numpy()

    if model_type.lower() == "lightgbm":
        if not HAVE_LGBM:
            raise RuntimeError("lightgbm package is not installed.")
        model = LGBMRegressor(
            n_estimators=100,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )
        model.fit(X_train, y_train)
    elif model_type.lower() == "xgboost" and HAVE_XGB:
        model = XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            reg_lambda=2.0,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=20,
            eval_metric="rmse",
            random_state=42,
            n_jobs=1,
        )
        n = len(train_df)
        val_size = max(20, int(0.15 * n))
        X_fit, y_fit = X_train[:-val_size], y_train[:-val_size]
        X_val, y_val = X_train[-val_size:], y_train[-val_size:]
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model = HistGradientBoostingRegressor(max_depth=3, max_iter=200, l2_regularization=2.0, random_state=42)
        model.fit(X_train, y_train)

    return model.predict(X_test)


def main():
    parser = argparse.ArgumentParser(description="LODO Cross-Validation Verification Harness")
    parser.add_argument("--model", type=str, default="xgboost", choices=["xgboost", "lightgbm"],
                        help="ML algorithm to evaluate for Stage 2 (xgboost or lightgbm)")
    args = parser.parse_args()

    print(f"=== STEP 3: LODO CROSS-VALIDATION FROM SCRATCH (Stage 2 Model: {args.model.upper()}) ===")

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
            preds[key] = fit_predict_model(train_df, test_df, target_col, model_type=args.model)

        c_lat, c_lon, c_height = local_enu_to_latlon(
            preds["east"], preds["north"], preds["up"],
            test_df["weighted_lat"].to_numpy(),
            test_df["weighted_lon"].to_numpy(),
            test_df["weighted_height"].to_numpy(),
        )

        t_lat = test_df["truth_lat"].to_numpy()
        t_lon = test_df["truth_lon"].to_numpy()
        t_h = test_df["truth_height"].to_numpy()

        # Compute Stage 3 Kalman Filtering and RTS Smoothing
        from gnss_utils import latlon_to_local_enu
        ref_lat, ref_lon, ref_h = test_df["weighted_lat"].iloc[0], test_df["weighted_lon"].iloc[0], test_df["weighted_height"].iloc[0]
        e, n_pos, u = latlon_to_local_enu(
            test_df["weighted_lat"].to_numpy(),
            test_df["weighted_lon"].to_numpy(),
            test_df["weighted_height"].to_numpy(),
            ref_lat, ref_lon, ref_h
        )
        dt_arr = np.insert(test_df["timestamp_utc"].diff().dt.total_seconds().to_numpy()[1:], 0, 1.0)
        
        # Stage 1 combined variance R
        if all(c in test_df.columns for c in ["b2b_std_x", "b2b_std_y", "b2b_std_z", "l5_std_x", "l5_std_y", "l5_std_z"]):
            var_b2b = (test_df["b2b_std_x"]**2 + test_df["b2b_std_y"]**2 + test_df["b2b_std_z"]**2) / 3.0
            var_l5  = (test_df["l5_std_x"]**2  + test_df["l5_std_y"]**2  + test_df["l5_std_z"]**2)  / 3.0
            r_var = 1.0 / (1.0 / var_b2b.clip(lower=1e-6) + 1.0 / var_l5.clip(lower=1e-6)).to_numpy()
        else:
            r_var = np.full(n_epochs, 0.25)

        ke, kn, ku = kalman_filter_track(e, n_pos, u, r_var, dt_arr)
        klat, klon, kheight = local_enu_to_latlon(ke, kn, ku, ref_lat, ref_lon, ref_h)

        se, sn, su, _, _, _ = rts_smooth_track(e, n_pos, u, r_var, dt_arr, accel_noise_std=2.0)["rts"]
        slat, slon, sheight = local_enu_to_latlon(se, sn, su, ref_lat, ref_lon, ref_h)

        # Compute per-epoch horizontal errors
        err_spp_h = np.array([horiz_dist(test_df["spp_lat"].iloc[i], test_df["spp_lon"].iloc[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_b2b_h = np.array([horiz_dist(test_df["b2b_lat"].iloc[i], test_df["b2b_lon"].iloc[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_l5_h  = np.array([horiz_dist(test_df["l5_lat"].iloc[i], test_df["l5_lon"].iloc[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_s1_h  = test_df["weighted_horizontal_error_m"].to_numpy()
        err_s2_h  = np.array([horiz_dist(c_lat[i], c_lon[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_s3_h  = np.array([horiz_dist(klat[i], klon[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])
        err_rts_h = np.array([horiz_dist(slat[i], slon[i], t_lat[i], t_lon[i]) for i in range(n_epochs)])

        # Compute per-epoch vertical errors
        err_spp_v = np.abs(test_df["spp_height"].to_numpy() - t_h)
        err_b2b_v = np.abs(test_df["b2b_height"].to_numpy() - t_h)
        err_l5_v  = np.abs(test_df["l5_height"].to_numpy() - t_h)
        err_s1_v  = test_df["weighted_vertical_error_m"].to_numpy()
        err_s2_v  = np.abs(c_height - t_h)
        err_s3_v  = np.abs(kheight - t_h)
        err_rts_v = np.abs(sheight - t_h)

        res = {
            "round": test_idx,
            "n_epochs": n_epochs,
            "err_spp_h": err_spp_h, "err_b2b_h": err_b2b_h, "err_l5_h": err_l5_h,
            "err_s1_h": err_s1_h, "err_s2_h": err_s2_h, "err_s3_h": err_s3_h, "err_rts_h": err_rts_h,
            "err_spp_v": err_spp_v, "err_b2b_v": err_b2b_v, "err_l5_v": err_l5_v,
            "err_s1_v": err_s1_v, "err_s2_v": err_s2_v, "err_s3_v": err_s3_v, "err_rts_v": err_rts_v,
        }
        results.append(res)

        print(f"\n==================== ROUND {test_idx} (N={n_epochs} epochs) ====================")
        print(f"METHOD                     HORIZONTAL (Mean / RMS)      VERTICAL (Mean / RMS)")
        print(f"SPP Baseline:              {err_spp_h.mean():.3f} m / {calc_rms(err_spp_h):.3f} m      {err_spp_v.mean():.3f} m / {calc_rms(err_spp_v):.3f} m")
        print(f"B2B Baseline:              {err_b2b_h.mean():.3f} m / {calc_rms(err_b2b_h):.3f} m      {err_b2b_v.mean():.3f} m / {calc_rms(err_b2b_v):.3f} m")
        print(f"L5 Baseline:               {err_l5_h.mean():.3f} m / {calc_rms(err_l5_h):.3f} m      {err_l5_v.mean():.3f} m / {calc_rms(err_l5_v):.3f} m")
        print(f"Stage 1 Physics:           {err_s1_h.mean():.3f} m / {calc_rms(err_s1_h):.3f} m      {err_s1_v.mean():.3f} m / {calc_rms(err_s1_v):.3f} m")
        print(f"Stage 2 ML ({args.model.upper()}):         {err_s2_h.mean():.3f} m / {calc_rms(err_s2_h):.3f} m      {err_s2_v.mean():.3f} m / {calc_rms(err_s2_v):.3f} m")
        print(f"Stage 3 Kalman (CV):       {err_s3_h.mean():.3f} m / {calc_rms(err_s3_h):.3f} m      {err_s3_v.mean():.3f} m / {calc_rms(err_s3_v):.3f} m")
        print(f"RTS Smoother:              {err_rts_h.mean():.3f} m / {calc_rms(err_rts_h):.3f} m      {err_rts_v.mean():.3f} m / {calc_rms(err_rts_v):.3f} m")

    # Pooled weighted RMS across all 3 rounds
    all_spp_h = np.concatenate([r["err_spp_h"] for r in results])
    all_b2b_h = np.concatenate([r["err_b2b_h"] for r in results])
    all_l5_h  = np.concatenate([r["err_l5_h"]  for r in results])
    all_s1_h  = np.concatenate([r["err_s1_h"]  for r in results])
    all_s2_h  = np.concatenate([r["err_s2_h"]  for r in results])
    all_s3_h  = np.concatenate([r["err_s3_h"]  for r in results])
    all_rts_h = np.concatenate([r["err_rts_h"] for r in results])

    all_spp_v = np.concatenate([r["err_spp_v"] for r in results])
    all_b2b_v = np.concatenate([r["err_b2b_v"] for r in results])
    all_l5_v  = np.concatenate([r["err_l5_v"]  for r in results])
    all_s1_v  = np.concatenate([r["err_s1_v"]  for r in results])
    all_s2_v  = np.concatenate([r["err_s2_v"]  for r in results])
    all_s3_v  = np.concatenate([r["err_s3_v"]  for r in results])
    all_rts_v = np.concatenate([r["err_rts_v"] for r in results])

    total_epochs = sum([r["n_epochs"] for r in results])

    print(f"\n==================== OVERALL POOLED LODO CV (Total Epochs N={total_epochs}) ====================")
    print(f"METHOD                     HORIZONTAL (Mean / RMS)      VERTICAL (Mean / RMS)")
    print(f"SPP Baseline:              {all_spp_h.mean():.3f} m / {calc_rms(all_spp_h):.3f} m      {all_spp_v.mean():.3f} m / {calc_rms(all_spp_v):.3f} m")
    print(f"B2B Baseline:              {all_b2b_h.mean():.3f} m / {calc_rms(all_b2b_h):.3f} m      {all_b2b_v.mean():.3f} m / {calc_rms(all_b2b_v):.3f} m")
    print(f"L5 Baseline:               {all_l5_h.mean():.3f} m / {calc_rms(all_l5_h):.3f} m      {all_l5_v.mean():.3f} m / {calc_rms(all_l5_v):.3f} m")
    print(f"Stage 1 Physics:           {all_s1_h.mean():.3f} m / {calc_rms(all_s1_h):.3f} m      {all_s1_v.mean():.3f} m / {calc_rms(all_s1_v):.3f} m")
    print(f"Stage 2 ML ({args.model.upper()}):         {all_s2_h.mean():.3f} m / {calc_rms(all_s2_h):.3f} m      {all_s2_v.mean():.3f} m / {calc_rms(all_s2_v):.3f} m")
    print(f"Stage 3 Kalman (CV):       {all_s3_h.mean():.3f} m / {calc_rms(all_s3_h):.3f} m      {all_s3_v.mean():.3f} m / {calc_rms(all_s3_v):.3f} m")
    print(f"RTS Smoother:              {all_rts_h.mean():.3f} m / {calc_rms(all_rts_h):.3f} m      {all_rts_v.mean():.3f} m / {calc_rms(all_rts_v):.3f} m")


if __name__ == "__main__":
    main()
