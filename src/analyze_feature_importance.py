import pandas as pd
import numpy as np
import sys
from pathlib import Path
from xgboost import XGBRegressor

sys.path.insert(0, 'src')
from train_fusion_model import FEATURE_COLUMNS, load_round

# Load training data
base = Path('data/processed')
training_rounds = []
for r, subdir in [(1, 'Round1 1026-1035'), (2, 'Round2 1049-1057'), (3, 'Round3 1105-1111')]:
    fd = base / subdir / f'round{r}_fusion_dataset.csv'
    be = base / subdir / f'round{r}_baseline_error.csv'
    training_rounds.append(load_round(str(fd), str(be)))
train_df = pd.concat(training_rounds, ignore_index=True)

X_train = train_df[FEATURE_COLUMNS].to_numpy()

print('=== XGBOOST FEATURE IMPORTANCE ANALYSIS ===\n')

for target_col, key in [('target_east_m', 'East'), ('target_north_m', 'North'), ('target_up_m', 'Up (Vertical)')]:
    y_train = train_df[target_col].to_numpy()
    model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        reg_lambda=2.0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    importances = model.feature_importances_
    fi_df = pd.DataFrame({'Feature': FEATURE_COLUMNS, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=False).reset_index(drop=True)
    
    print(f'--- Target: {key} ({target_col}) ---')
    print('Top 10 Most Important Features:')
    for idx, row in fi_df.head(10).iterrows():
        feat = row['Feature']
        imp = row['Importance']
        print(f'  {idx+1:2d}. {feat:<32s}: {imp:6.4f} ({imp*100:5.1f}%)')
    
    # Calculate cumulative importance of top lat/lon/height features
    coord_feats = [f for f in FEATURE_COLUMNS if any(k in f for k in ['lat', 'lon', 'height'])]
    coord_imp = fi_df[fi_df['Feature'].isin(coord_feats)]['Importance'].sum()
    print(f'  --> Total Coordinate-based (lat/lon/height) Feature Importance: {coord_imp*100:.1f}%\n')
