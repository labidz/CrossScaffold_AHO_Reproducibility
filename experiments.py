"""Main ML experiments: standard CV, leave-one-scaffold-out, multi-model comparison."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

OUT = Path('results')
OUT.mkdir(exist_ok=True)

# Load
react_fps = np.load('react_fps.npy')
lig_fps = np.load('lig_fps.npy')
react_descs = np.load('react_descs.npy')
lig_descs = np.load('lig_descs.npy')
sol_descs = np.load('sol_descs.npy')
meta = pd.read_parquet('meta.parquet')

print(f"N reactions: {len(meta)}")
print(f"Scaffolds: {meta['Scaffold type'].value_counts().to_dict()}")

# One-hot encode metal and olefin type
metal_dummies = pd.get_dummies(meta['Metal'], prefix='metal').astype(np.float32).values
olefin_dummies = pd.get_dummies(meta['Olefin Type'], prefix='olefin').astype(np.float32).values

# Numeric conditions
numeric = meta[['Pressure/atm', 'Temperature/C', 'log_SC']].astype(np.float32).values

# Build descriptor-only feature matrix (interpretable)
X_desc = np.hstack([
    react_descs, lig_descs, sol_descs,
    metal_dummies, olefin_dummies, numeric,
]).astype(np.float32)

# Build full feature matrix (descriptors + fingerprints)
X_full = np.hstack([
    react_fps.astype(np.float32),
    lig_fps.astype(np.float32),
    X_desc,
]).astype(np.float32)

y = meta['ddG'].astype(np.float32).values

print(f"\nFeature matrix shapes: descriptors-only={X_desc.shape}, full={X_full.shape}")
print(f"Target ddG: mean={y.mean():.3f}, std={y.std():.3f}")

# Build feature names for SHAP
desc_names_substrate = [f'sub_{n}' for n in [
    'MolWt','LogP','TPSA','NumHBA','NumHBD','NumRotBonds','NumAromaticRings',
    'NumAliphaticRings','NumHeteroatoms','FractionCSP3','BalabanJ','BertzCT',
    'NumSaturatedRings','HeavyAtomCount','NumHeavyAtoms']]
desc_names_lig = [f'lig_{n}' for n in [
    'MolWt','LogP','TPSA','NumHBA','NumHBD','NumRotBonds','NumAromaticRings',
    'NumAliphaticRings','NumHeteroatoms','FractionCSP3','BalabanJ','BertzCT',
    'NumSaturatedRings','HeavyAtomCount','NumHeavyAtoms']]
desc_names_sol = [f'sol_{n}' for n in [
    'MolWt','LogP','TPSA','NumHBA','NumHBD','NumRotBonds','NumAromaticRings',
    'NumAliphaticRings','NumHeteroatoms','FractionCSP3','BalabanJ','BertzCT',
    'NumSaturatedRings','HeavyAtomCount','NumHeavyAtoms']]
metal_names = [f'metal_{m}' for m in pd.get_dummies(meta['Metal'], prefix='metal').columns.str.replace('metal_','')]
olefin_names = [f'olefin_{o}' for o in pd.get_dummies(meta['Olefin Type'], prefix='olefin').columns.str.replace('olefin_','')]
numeric_names = ['Pressure_atm', 'Temperature_C', 'log_SC']

DESC_FEATURE_NAMES = desc_names_substrate + desc_names_lig + desc_names_sol + metal_names + olefin_names + numeric_names
print(f"\nDescriptor feature count: {len(DESC_FEATURE_NAMES)} (matches X_desc shape: {X_desc.shape[1]})")
assert len(DESC_FEATURE_NAMES) == X_desc.shape[1]

# Save feature names
with open(OUT / 'feature_names.json', 'w') as f:
    json.dump(DESC_FEATURE_NAMES, f)

# ============================================================
# Experiment 1: Standard 5-fold CV across all data
# ============================================================
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rho, _ = spearmanr(y_true, y_pred)
    return {'MAE': float(mae), 'R2': float(r2), 'Spearman': float(rho)}

def make_models():
    return {
        'RandomForest': RandomForestRegressor(
            n_estimators=200, max_features='sqrt', n_jobs=-1, random_state=42),
        'XGBoost': xgb.XGBRegressor(
            n_estimators=400, max_depth=8, learning_rate=0.05,
            n_jobs=-1, random_state=42, verbosity=0),
        'LightGBM': lgb.LGBMRegressor(
            n_estimators=400, max_depth=-1, num_leaves=63,
            learning_rate=0.05, n_jobs=-1, random_state=42, verbose=-1),
    }

def cv_score(X, y, n_splits=5, label=''):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = {name: [] for name in make_models()}
    for fold, (tr, te) in enumerate(kf.split(X)):
        for name, m in make_models().items():
            m.fit(X[tr], y[tr])
            yp = m.predict(X[te])
            fold_results[name].append(evaluate(y[te], yp))
    summary = {}
    for name, fr in fold_results.items():
        df = pd.DataFrame(fr)
        summary[name] = {
            'MAE_mean': float(df['MAE'].mean()), 'MAE_std': float(df['MAE'].std()),
            'R2_mean': float(df['R2'].mean()), 'R2_std': float(df['R2'].std()),
            'Spearman_mean': float(df['Spearman'].mean()), 'Spearman_std': float(df['Spearman'].std()),
        }
    print(f"\n=== {label} ===")
    for name, s in summary.items():
        print(f"  {name:14s}  MAE={s['MAE_mean']:.3f}±{s['MAE_std']:.3f}  "
              f"R2={s['R2_mean']:.3f}±{s['R2_std']:.3f}  "
              f"Spearman={s['Spearman_mean']:.3f}±{s['Spearman_std']:.3f}")
    return summary

print("\n" + "="*70)
print("EXPERIMENT 1: 5-fold CV (random split)")
print("="*70)
res_desc = cv_score(X_desc, y, label="Descriptors only")
res_full = cv_score(X_full, y, label="Descriptors + Morgan FP")

with open(OUT / 'exp1_cv.json', 'w') as f:
    json.dump({'descriptors': res_desc, 'full': res_full}, f, indent=2)

