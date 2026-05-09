"""Experiment 3: Within-scaffold CV — establishes that within-class prediction works well,
making the LOSO failure a genuine cross-class generalization issue rather than just hard data."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

OUT = Path('results')

react_fps = np.load('react_fps.npy')
lig_fps = np.load('lig_fps.npy')
react_descs = np.load('react_descs.npy')
lig_descs = np.load('lig_descs.npy')
sol_descs = np.load('sol_descs.npy')
meta = pd.read_parquet('meta.parquet')

metal_dummies = pd.get_dummies(meta['Metal'], prefix='metal').astype(np.float32).values
olefin_dummies = pd.get_dummies(meta['Olefin Type'], prefix='olefin').astype(np.float32).values
numeric = meta[['Pressure/atm', 'Temperature/C', 'log_SC']].astype(np.float32).values

X_full = np.hstack([react_fps.astype(np.float32), lig_fps.astype(np.float32),
                     react_descs, lig_descs, sol_descs,
                     metal_dummies, olefin_dummies, numeric]).astype(np.float32)
y = meta['ddG'].astype(np.float32).values
scaffolds = meta['Scaffold type'].values

scaffold_classes = ['P,N type', 'binol type', 'double P type', 'ferrocene type', 'single P type']

print("="*70)
print("EXPERIMENT 3: Within-scaffold 5-fold CV (descriptors+FP, LightGBM)")
print("="*70)

results = {}
for sc in scaffold_classes:
    mask = (scaffolds == sc)
    Xs, ys = X_full[mask], y[mask]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold = []
    for tr, te in kf.split(Xs):
        m = lgb.LGBMRegressor(n_estimators=400, num_leaves=63, learning_rate=0.05,
                                n_jobs=-1, random_state=42, verbose=-1)
        m.fit(Xs[tr], ys[tr])
        yp = m.predict(Xs[te])
        fold.append({
            'MAE': mean_absolute_error(ys[te], yp),
            'R2': r2_score(ys[te], yp),
            'Spearman': spearmanr(ys[te], yp)[0],
        })
    df = pd.DataFrame(fold)
    summary = {
        'N': int(mask.sum()),
        'MAE_mean': float(df['MAE'].mean()), 'MAE_std': float(df['MAE'].std()),
        'R2_mean': float(df['R2'].mean()), 'R2_std': float(df['R2'].std()),
        'Spearman_mean': float(df['Spearman'].mean()), 'Spearman_std': float(df['Spearman'].std()),
    }
    results[sc] = summary
    print(f"  {sc:14s}  N={summary['N']:5d}  "
          f"MAE={summary['MAE_mean']:.3f}±{summary['MAE_std']:.3f}  "
          f"R2={summary['R2_mean']:.3f}±{summary['R2_std']:.3f}  "
          f"Spearman={summary['Spearman_mean']:.3f}±{summary['Spearman_std']:.3f}")

with open(OUT / 'exp3_within_scaffold.json', 'w') as f:
    json.dump(results, f, indent=2)
