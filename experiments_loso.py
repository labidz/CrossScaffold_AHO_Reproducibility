"""Experiment 2: Leave-one-scaffold-out cross-validation.
This is the headline experiment — tests cross-scaffold transferability."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

OUT = Path('results')

# Load
react_fps = np.load('react_fps.npy')
lig_fps = np.load('lig_fps.npy')
react_descs = np.load('react_descs.npy')
lig_descs = np.load('lig_descs.npy')
sol_descs = np.load('sol_descs.npy')
meta = pd.read_parquet('meta.parquet')

metal_dummies = pd.get_dummies(meta['Metal'], prefix='metal').astype(np.float32).values
olefin_dummies = pd.get_dummies(meta['Olefin Type'], prefix='olefin').astype(np.float32).values
numeric = meta[['Pressure/atm', 'Temperature/C', 'log_SC']].astype(np.float32).values

X_desc = np.hstack([react_descs, lig_descs, sol_descs, metal_dummies, olefin_dummies, numeric]).astype(np.float32)
X_full = np.hstack([react_fps.astype(np.float32), lig_fps.astype(np.float32), X_desc]).astype(np.float32)
y = meta['ddG'].astype(np.float32).values
scaffolds = meta['Scaffold type'].values

def evaluate(y_true, y_pred):
    return {
        'MAE': float(mean_absolute_error(y_true, y_pred)),
        'R2': float(r2_score(y_true, y_pred)),
        'Spearman': float(spearmanr(y_true, y_pred)[0]),
        'N_test': int(len(y_true)),
    }

def make_xgb():
    return xgb.XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.05,
                             n_jobs=-1, random_state=42, verbosity=0)

def make_lgb():
    return lgb.LGBMRegressor(n_estimators=400, num_leaves=63, learning_rate=0.05,
                              n_jobs=-1, random_state=42, verbose=-1)

def make_rf():
    return RandomForestRegressor(n_estimators=200, max_features='sqrt', n_jobs=-1, random_state=42)

scaffold_classes = ['P,N type', 'binol type', 'double P type', 'ferrocene type', 'single P type']

print("="*70)
print("EXPERIMENT 2: Leave-one-scaffold-out (LOSO) — cross-scaffold transfer")
print("="*70)

results = {'descriptors': {}, 'full': {}}
for X, label, key in [(X_desc, 'Descriptors only', 'descriptors'),
                       (X_full, 'Descriptors + Morgan FP', 'full')]:
    print(f"\n--- {label} ---")
    for held_out in scaffold_classes:
        mask_test = (scaffolds == held_out)
        mask_train = ~mask_test & np.isin(scaffolds, scaffold_classes)
        X_tr, X_te = X[mask_train], X[mask_test]
        y_tr, y_te = y[mask_train], y[mask_test]
        if len(y_te) < 10:
            continue
        results[key][held_out] = {}
        for mname, m in [('XGBoost', make_xgb()), ('LightGBM', make_lgb()), ('RandomForest', make_rf())]:
            m.fit(X_tr, y_tr)
            yp = m.predict(X_te)
            res = evaluate(y_te, yp)
            results[key][held_out][mname] = res
            print(f"  HoldOut={held_out:14s} N_te={res['N_test']:5d}  {mname:12s}  "
                  f"MAE={res['MAE']:.3f}  R2={res['R2']:.3f}  Spearman={res['Spearman']:.3f}")

with open(OUT / 'exp2_loso.json', 'w') as f:
    json.dump(results, f, indent=2)

# Summary table
print("\n" + "="*70)
print("LOSO summary (LightGBM, descriptors+FP):")
print("="*70)
for sc in scaffold_classes:
    if sc in results['full']:
        r = results['full'][sc]['LightGBM']
        print(f"  {sc:14s}  N_te={r['N_test']:5d}  MAE={r['MAE']:.3f}  R2={r['R2']:.3f}  Sp={r['Spearman']:.3f}")
