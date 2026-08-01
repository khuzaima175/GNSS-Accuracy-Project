"""
verify_step4_determinism.py

Step 4 verification script:
Runs the training/export script twice consecutively and compares the SHA-256 and MD5 hashes
of the resulting exported model binary files (stage2_up.joblib) directly to prove bit-exact determinism.
"""

import sys
import shutil
import hashlib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import export_production_model


def file_hashes(filepath):
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def main():
    print("=== STEP 4: DETERMINISM VERIFICATION (HASH-DIFF) ===")
    
    verification_dir = PROJECT_DIR / "verification"
    verification_dir.mkdir(exist_ok=True)
    
    prod_model = PROJECT_DIR / "models" / "production_v1" / "stage2_up.joblib"
    
    run1_joblib = verification_dir / "stage2_up_run1.joblib"
    run2_joblib = verification_dir / "stage2_up_run2.joblib"

    # --- Run 1 ---
    print("\n--- 1. Executing Export Run 1 ---")
    export_production_model.main()
    shutil.copy2(prod_model, run1_joblib)
    sha1, md5_1 = file_hashes(run1_joblib)
    print(f"Run 1 SHA-256: {sha1}")
    print(f"Run 1 MD5:    {md5_1}")

    # --- Run 2 ---
    print("\n--- 2. Executing Export Run 2 ---")
    export_production_model.main()
    shutil.copy2(prod_model, run2_joblib)
    sha2, md5_2 = file_hashes(run2_joblib)
    print(f"Run 2 SHA-256: {sha2}")
    print(f"Run 2 MD5:    {md5_2}")

    # --- Hash Diff Comparison ---
    print("\n--- 3. Direct Hash-Diff Comparison ---")
    print(f"RUN_1_SHA256: {sha1}")
    print(f"RUN_2_SHA256: {sha2}")
    print(f"SHA256_MATCH: {sha1 == sha2}")
    print(f"RUN_1_MD5:    {md5_1}")
    print(f"RUN_2_MD5:    {md5_2}")
    print(f"MD5_MATCH:    {md5_1 == md5_2}")
    print(f"BIT_EXACT_DETERMINISTIC: {sha1 == sha2 and md5_1 == md5_2}")


if __name__ == "__main__":
    main()
