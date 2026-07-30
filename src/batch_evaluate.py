"""
Batch-evaluates all raw vs ground-truth NRTK logs across all rounds.
Finds matched pairs in data/processed/RoundN ... and runs merge_and_evaluate.

Generates the following outputs in each round directory:
  - roundN_spp_error.csv
  - roundN_b2b_error.csv
  - roundN_l5_error.csv

Usage:
    python batch_evaluate.py [--tolerance SECONDS]

    --tolerance SECONDS  Maximum time gap (seconds) for a raw→truth match to be
                         accepted. Default: 1.0. Use 0.2 for a tighter check to
                         verify that timing slop isn't inflating error numbers.
"""

import argparse
from pathlib import Path
import sys

# Ensure src directory is in the path
sys.path.append(str(Path(__file__).parent))
from merge_and_evaluate import merge_and_evaluate
from evaluate_epoch_log import main as run_epoch_log


def main():
    parser = argparse.ArgumentParser(description="Batch-evaluate GNSS error across all rounds.")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1.0,
        metavar="SECONDS",
        help="Max time gap (s) for raw→truth matching. Default: 1.0. Try 0.2 to check for timing slop.",
    )
    args = parser.parse_args()
    tolerance = args.tolerance
    if tolerance != 1.0:
        print(f"[INFO] Using tighter timestamp tolerance: {tolerance}s (default is 1.0s)")

    processed_root = Path("data/processed")
    rounds = [1, 2, 3]
    sources = ["spp", "b2b", "l5"]

    for r in rounds:
        # Find round directory
        round_dirs = list(processed_root.glob(f"Round{r}*"))
        if not round_dirs:
            print(f"Round {r} directory not found.")
            continue
        round_dir = round_dirs[0]

        # Find NRTK (truth) directory
        nrtk_dirs = list(round_dir.glob("*NRTK*"))
        if not nrtk_dirs:
            print(f"No NRTK ground-truth directory found in {round_dir}")
            continue
        nrtk_files = list(nrtk_dirs[0].glob("*.csv"))
        if not nrtk_files:
            print(f"No CSV files found in NRTK directory {nrtk_dirs[0]}")
            continue
        truth_csv = nrtk_files[0]

        for s in sources:
            # Find matching raw directory
            if s == "spp":
                raw_dirs = list(round_dir.glob("*SPP*"))
            elif s == "b2b":
                raw_dirs = list(round_dir.glob("*B2B*")) or list(round_dir.glob("*162*"))
            elif s == "l5":
                raw_dirs = list(round_dir.glob("*L5*")) or list(round_dir.glob("*164*"))

            if not raw_dirs:
                print(f"No directory found for {s} in {round_dir}")
                continue

            raw_files = list(raw_dirs[0].glob("*.csv"))
            # Exclude round*_error.csv files if they exist in the raw folder (unlikely, but safe)
            raw_files = [f for f in raw_files if f.is_file() and "_error" not in f.name]
            if not raw_files:
                print(f"No raw CSV found in {raw_dirs[0]}")
                continue
            raw_csv = raw_files[0]

            output_csv = round_dir / f"round{r}_{s}_error.csv"
            print(f"\n==========================================")
            print(f"EVALUATING: Round {r} - {s.upper()}")
            print(f"==========================================")
            print(f"Raw:   {raw_csv}")
            print(f"Truth: {truth_csv}")
            print(f"Out:   {output_csv}")

            try:
                merge_and_evaluate(str(raw_csv), str(truth_csv), str(output_csv),
                                   tolerance_seconds=tolerance)
            except Exception as e:
                print(f"Error evaluating Round {r} {s}: {e}")

    # After all raw error CSVs are (re)generated, update the epoch-by-epoch
    # full log and summary statistics tables.
    print("\n==========================================")
    print("GENERATING EPOCH-BY-EPOCH FULL LOG & SUMMARY STATS")
    print("==========================================")
    try:
        run_epoch_log()
    except Exception as e:
        print(f"[WARNING] Epoch log generation failed: {e}")


if __name__ == "__main__":
    main()
