"""
verify_step2_pretrained_vs_retrained.py

Step 2 verification script:
1. Runs inference using saved production model on 10 KM/Round 1.
2. Retrains production model from scratch using export_production_model.py logic.
3. Runs inference again using the retrained model on 10 KM/Round 1.
4. Computes and prints full 64-char SHA-256 hashes of both trajectories and max coordinate differences.
"""

import sys
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

# Add src to sys.path
PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import export_production_model
import predict_new_drives


def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=== STEP 2: PRE-TRAINED VS RETRAINED MODEL COMPARISON ===")
    
    test_drive = PROJECT_DIR / "10 KM" / "Round 1"
    verification_dir = PROJECT_DIR / "verification"
    verification_dir.mkdir(exist_ok=True)
    
    pretrained_out = verification_dir / "pretrained_trajectory.csv"
    retrained_out = verification_dir / "retrained_trajectory.csv"

    # 1. Run inference with existing pre-trained model
    print("\n--- 1. Running inference with pre-trained model ---")
    model, metadata = predict_new_drives.load_production_model()
    spp_f, b2b_f, l5_f = predict_new_drives.locate_drive_files(str(test_drive))
    spp_c, b2b_c, l5_c, sat_c = predict_new_drives.parse_and_extract_features(str(test_drive), spp_f, b2b_f, l5_f)
    blind_df1 = predict_new_drives.build_blind_features_with_sat(spp_c, b2b_c, l5_c, sat_c)
    pred_df1 = predict_new_drives.run_pipeline_inference(blind_df1, model, metadata, enable_experimental_ml=True)
    
    out_cols = [
        "timestamp_utc", 
        "spp_lat", "spp_lon", "spp_height",
        "weighted_lat", "weighted_lon", "weighted_height",
        "corrected_lat", "corrected_lon", "corrected_height",
        "kalman_lat", "kalman_lon", "kalman_height",
        "low_confidence"
    ]
    pred_df1[out_cols].to_csv(pretrained_out, index=False)
    predict_new_drives.clean_temp_parsed(str(test_drive))

    hash_pretrained = get_sha256(pretrained_out)
    print(f"Pre-trained trajectory SHA-256: {hash_pretrained}")

    # 2. Retrain model from scratch
    print("\n--- 2. Retraining model from scratch ---")
    export_production_model.main()

    # 3. Run inference with retrained model
    print("\n--- 3. Running inference with retrained model ---")
    model_retrained, metadata_retrained = predict_new_drives.load_production_model()
    spp_f, b2b_f, l5_f = predict_new_drives.locate_drive_files(str(test_drive))
    spp_c, b2b_c, l5_c, sat_c = predict_new_drives.parse_and_extract_features(str(test_drive), spp_f, b2b_f, l5_f)
    blind_df2 = predict_new_drives.build_blind_features_with_sat(spp_c, b2b_c, l5_c, sat_c)
    pred_df2 = predict_new_drives.run_pipeline_inference(blind_df2, model_retrained, metadata_retrained, enable_experimental_ml=True)
    pred_df2[out_cols].to_csv(retrained_out, index=False)
    predict_new_drives.clean_temp_parsed(str(test_drive))

    hash_retrained = get_sha256(retrained_out)
    print(f"Retrained trajectory SHA-256:   {hash_retrained}")

    # 4. Compare trajectories
    df1 = pd.read_csv(pretrained_out)
    df2 = pd.read_csv(retrained_out)

    print("\n--- 4. Max Coordinate Differences ---")
    coord_cols = ["corrected_lat", "corrected_lon", "corrected_height", "kalman_lat", "kalman_lon", "kalman_height"]
    for col in coord_cols:
        diff = np.abs(df1[col] - df2[col]).max()
        print(f"  Max diff {col}: {diff:.10e}")

    print("\n--- SUMMARY ---")
    print(f"PRETRAINED_TRAJECTORY_SHA256: {hash_pretrained}")
    print(f"RETRAINED_TRAJECTORY_SHA256:  {hash_retrained}")
    print(f"BIT_EXACT_MATCH: {hash_pretrained == hash_retrained}")

if __name__ == "__main__":
    main()
