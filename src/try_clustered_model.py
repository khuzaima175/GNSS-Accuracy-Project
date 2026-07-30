"""
try_clustered_model.py

Experiment 3: Environmental Clustering Models
Clusters epochs by signal environment (Open Sky vs Degraded / Urban Canyon)
and fits separate simple models per cluster.

STRICT SAFETY RULE:
Enforces minimum cluster size (>= 100 training rows). If 3 clusters produce
a thin cluster, automatically collapses to 2 clusters.
"""

import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from pyproj import Geod

from train_fusion_model import load_round, FEATURE_COLUMNS, local_enu_to_latlon

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAVE_XGB = False

GEOD = Geod(ellps="WGS84")

CLUSTER_FEATURES = ["pdop", "snr_mean", "snr_std", "spp_num_sats"]


def horizontal_distance_m(lat1, lon1, lat2, lon2):
    _, _, dist = GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def get_cluster_assignments(train_df, test_df, n_clusters=3):
    X_train = train_df[CLUSTER_FEATURES].fillna(0).to_numpy()
    X_test = test_df[CLUSTER_FEATURES].fillna(0).to_numpy()

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_clusters = kmeans.fit_predict(X_train)
    
    # Check minimum cluster size
    counts = np.bincount(train_clusters, minlength=n_clusters)
    print(f"  Cluster counts (k={n_clusters}): {counts.tolist()}")
    
    if np.any(counts < 100) and n_clusters > 2:
        print("  WARNING: A cluster has <100 rows! Collapsing from k=3 to k=2 clusters for robustness.")
        return get_cluster_assignments(train_df, test_df, n_clusters=2)

    test_clusters = kmeans.predict(X_test)
    return train_clusters, test_clusters, kmeans.n_clusters


def fit_predict_cluster(train_df, test_df, train_clusters, test_clusters, target_col):
    preds = np.zeros(len(test_df))
    
    unique_clusters = np.unique(test_clusters)
    for c in unique_clusters:
        train_mask = (train_clusters == c)
        test_mask = (test_clusters == c)
        
        if not np.any(test_mask):
            continue
            
        X_tr = train_df.loc[train_mask, FEATURE_COLUMNS].to_numpy()
        y_tr = train_df.loc[train_mask, target_col].to_numpy()
        X_te = test_df.loc[test_mask, FEATURE_COLUMNS].to_numpy()
        
        if HAVE_XGB:
            model = XGBRegressor(n_estimators=100, max_depth=2, learning_rate=0.05, reg_lambda=2.0)
        else:
            model = HistGradientBoostingRegressor(max_depth=2, max_iter=100)
            
        model.fit(X_tr, y_tr)
        preds[test_mask] = model.predict(X_te)
        
    return preds


def run_experiment_3(round_files):
    rounds = {}
    for i in range(0, len(round_files), 2):
        idx = i // 2 + 1
        rounds[idx] = load_round(round_files[i], round_files[i + 1])

    results = {}
    all_h, all_base_h = [], []

    print("\n--- Environmental Clustering Model LORO CV ---")
    for test_idx in sorted(rounds.keys()):
        train_df = pd.concat([rounds[i] for i in rounds if i != test_idx], ignore_index=True)
        test_df = rounds[test_idx]

        train_c, test_c, k_used = get_cluster_assignments(train_df, test_df, n_clusters=3)

        pred_east = fit_predict_cluster(train_df, test_df, train_c, test_c, "target_east_m")
        pred_north = fit_predict_cluster(train_df, test_df, train_c, test_c, "target_north_m")
        pred_up = fit_predict_cluster(train_df, test_df, train_c, test_c, "target_up_m")

        corr_lat, corr_lon, _ = local_enu_to_latlon(
            pred_east, pred_north, pred_up,
            test_df["weighted_lat"].to_numpy(), test_df["weighted_lon"].to_numpy(),
            test_df["weighted_height"].to_numpy()
        )

        h_err = np.array([
            horizontal_distance_m(corr_lat[k], corr_lon[k], test_df["truth_lat"].iloc[k], test_df["truth_lon"].iloc[k])
            for k in range(len(test_df))
        ])
        base_h = test_df["weighted_horizontal_error_m"].to_numpy()

        all_h.append(h_err)
        all_base_h.append(base_h)

        change = 100 * (1 - h_err.mean() / base_h.mean())
        results[f"Fold_{test_idx}"] = {
            "n": len(test_df),
            "k_clusters": k_used,
            "baseline_mean": base_h.mean(),
            "model_mean": h_err.mean(),
            "baseline_rms": np.sqrt((base_h**2).mean()),
            "model_rms": np.sqrt((h_err**2).mean()),
            "improvement_pct": change
        }
        print(f"  Fold {test_idx} (k={k_used}): Baseline={base_h.mean():.3f}m | ClusterModel={h_err.mean():.3f}m ({change:+.1f}%)")

    pooled_h = np.concatenate(all_h)
    pooled_base = np.concatenate(all_base_h)
    pooled_change = 100 * (1 - pooled_h.mean() / pooled_base.mean())

    results["Pooled"] = {
        "baseline_mean": pooled_base.mean(),
        "model_mean": pooled_h.mean(),
        "baseline_rms": np.sqrt((pooled_base**2).mean()),
        "model_rms": np.sqrt((pooled_h**2).mean()),
        "improvement_pct": pooled_change
    }
    print(f"  Pooled: Baseline={pooled_base.mean():.3f}m | ClusterModel={pooled_h.mean():.3f}m ({pooled_change:+.1f}%)")
    return results


if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python try_clustered_model.py round1_fusion.csv round1_base.csv round2_fusion.csv round2_base.csv round3_fusion.csv round3_base.csv")
        sys.exit(1)
    run_experiment_3(sys.argv[1:])
