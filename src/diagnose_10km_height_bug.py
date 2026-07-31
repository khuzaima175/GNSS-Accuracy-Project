import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, 'src')
from train_fusion_model import FEATURE_COLUMNS, load_round

# ============================================================
# 1. SPP height uniqueness check — is it flat/constant?
# ============================================================
for r in [1, 2]:
    df = pd.read_csv(f'10 KM/Round {r}/final_corrected_trajectory.csv')
    print(f'=== ROUND {r} HEIGHT COLUMN STATS ===')
    for col in ['spp_height', 'weighted_height', 'corrected_height', 'b2b_height', 'l5_height']:
        print(f'  {col}: nunique={df[col].nunique()}, mean={df[col].mean():.3f}, std={df[col].std():.3f}, '
              f'min={df[col].min():.3f}, max={df[col].max():.3f}')
    print()

# ============================================================
# 2. Feature range comparison: training data vs 10km data
# ============================================================
print('=== FEATURE RANGE: TRAINING DATA vs 10 KM DRIVES ===')

from build_baseline_estimate import nearest_merge

# Load training data
training_rounds = []
from pathlib import Path
base = Path('data/processed')
for r, subdir in [(1, 'Round1 1026-1035'), (2, 'Round2 1049-1057'), (3, 'Round3 1105-1111')]:
    fd = base / subdir / f'round{r}_fusion_dataset.csv'
    be = base / subdir / f'round{r}_baseline_error.csv'
    training_rounds.append(load_round(str(fd), str(be)))
train_df = pd.concat(training_rounds, ignore_index=True)

# Load 10km aligned features
aligned_r1 = pd.read_csv('10 KM/Round 1/10km_aligned_fusion_dataset.csv')
aligned_r2 = pd.read_csv('10 KM/Round 2/10km_aligned_fusion_dataset.csv')
blind_df = pd.concat([aligned_r1, aligned_r2], ignore_index=True)

feature_cols_available = [c for c in FEATURE_COLUMNS if c in train_df.columns and c in blind_df.columns]
print(f'Checking {len(feature_cols_available)} of {len(FEATURE_COLUMNS)} feature columns\n')

out_of_range = []
for col in feature_cols_available:
    tr_min, tr_max = train_df[col].min(), train_df[col].max()
    bl_min, bl_max = blind_df[col].dropna().min(), blind_df[col].dropna().max()
    pct_below = (blind_df[col].dropna() < tr_min).mean() * 100
    pct_above = (blind_df[col].dropna() > tr_max).mean() * 100
    pct_oor = pct_below + pct_above
    if pct_oor > 5:
        out_of_range.append((col, tr_min, tr_max, bl_min, bl_max, pct_oor))

if out_of_range:
    print('Features with >5% out-of-training-range values on 10km data:')
    print(f'  {"Feature":<35} {"Train Min":>10} {"Train Max":>10} {"10km Min":>10} {"10km Max":>10} {"OOR %":>8}')
    for col, tmn, tmx, bmn, bmx, pct in out_of_range:
        print(f'  {col:<35} {tmn:>10.3f} {tmx:>10.3f} {bmn:>10.3f} {bmx:>10.3f} {pct:>7.1f}%')
else:
    print('No features significantly out of training range.')

# ============================================================
# 3. Check the target_up_m distribution in training vs prediction
# ============================================================
print('\n=== TARGET_UP_M (vertical correction) in training data ===')
print(f'  mean={train_df["target_up_m"].mean():.4f}  std={train_df["target_up_m"].std():.4f}  '
      f'min={train_df["target_up_m"].min():.4f}  max={train_df["target_up_m"].max():.4f}')
