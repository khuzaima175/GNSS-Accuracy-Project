"""
batch_build_fusion_dataset.py

Runs build_fusion_dataset.py for all three rounds using the actual filenames
discovered in data/processed/. Each round's four source CSVs are hardcoded
below because the naming convention is inconsistent across sources (some files
use timestamps, others use human-readable session names with spaces).

Output (one file per round, written into the round's processed directory):
    data/processed/Round1 1026-1035/round1_fusion_dataset.csv
    data/processed/Round2 1049-1057/round2_fusion_dataset.csv
    data/processed/Round3 1105-1111/round3_fusion_dataset.csv

Usage (from project root):
    python src/batch_build_fusion_dataset.py data/processed
"""

import sys
from pathlib import Path
from build_fusion_dataset import build_fusion_dataset

ROUNDS = [
    {
        "round_n":  1,
        "root":     "Round1 1026-1035",
        "spp":      "1st_SPP/21082024_1030hrs1st.csv",
        "b2b":      "1st_162_B2B/20240821102622.csv",
        "l5":       "1st_164_L5/20240821102645.csv",
        "nrtk":     "1st_NRTK/21 Aug 2024_Propak NRTK1st.csv",
        "output":   "round1_fusion_dataset.csv",
    },
    {
        "round_n":  2,
        "root":     "Round2 1049-1057",
        "spp":      "2nd_SPP/21082024_1045hrs2nd.csv",
        "b2b":      "2nd_162B2B/20240821104903.csv",
        "l5":       "2nd_164_L5/20240821104952.csv",
        "nrtk":     "2nd_NRTK/21 Aug 2024_Propak NRTK2nd.csv",
        "output":   "round2_fusion_dataset.csv",
    },
    {
        "round_n":  3,
        "root":     "Round3 1105-1111",
        "spp":      "3rd_SPP/21082024_1106hrs3rd.csv",
        "b2b":      "3rd_162_B2B/20240821110410.csv",
        "l5":       "3rd_164_L5/20240821110506.csv",
        "nrtk":     "3rd_NRTK/21 Aug 2024_Propak NRTK.3rdgps.csv",
        "output":   "round3_fusion_dataset.csv",
    },
]


def main():
    if len(sys.argv) not in (1, 2):
        print("Usage: python src/batch_build_fusion_dataset.py [processed_root]")
        sys.exit(1)

    processed_root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("data/processed")

    if not processed_root.exists():
        print(f"ERROR: processed root not found: {processed_root.resolve()}")
        sys.exit(1)

    tolerance = 1.0  # seconds — same as merge_and_evaluate.py

    for cfg in ROUNDS:
        r = cfg["round_n"]
        round_dir = processed_root / cfg["root"]
        print(f"\n{'='*60}")
        print(f"  Round {r}: {cfg['root']}")
        print(f"{'='*60}")

        spp_path  = round_dir / cfg["spp"]
        b2b_path  = round_dir / cfg["b2b"]
        l5_path   = round_dir / cfg["l5"]
        nrtk_path = round_dir / cfg["nrtk"]
        out_path  = round_dir / cfg["output"]

        # Sanity-check inputs exist before attempting merge
        missing = [p for p in (spp_path, b2b_path, l5_path, nrtk_path) if not p.exists()]
        if missing:
            print(f"  [SKIP] Round {r} — missing input file(s):")
            for m in missing:
                print(f"         {m}")
            continue

        build_fusion_dataset(
            str(spp_path), str(b2b_path), str(l5_path), str(nrtk_path),
            str(out_path), tolerance_seconds=tolerance,
        )

    print("\nDone. Check each round directory for round*_fusion_dataset.csv.")


if __name__ == "__main__":
    main()
