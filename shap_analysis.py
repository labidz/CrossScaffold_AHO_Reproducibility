"""SHAP analysis per scaffold — find which descriptors dominate in each scaffold class.
Output: per-scaffold SHAP feature importance + cross-scaffold correlation matrix."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import lightgbm as lgb
import shap
import warnings
warnings.filterwarnings('ignore')

OUT = Path('results')

# Load
react_descs = np.load('react_descs.npy')
lig_descs = np.load('lig_descs.npy')
sol_descs = np.load('sol_descs.npy')
meta = pd.read_parquet('meta.parquet')

metal_dummies = pd.get_dummies(meta['Metal'], prefix='metal').astype(np.float32)
olefin_dummies = pd.get_dummies(meta['Olefin Type'], prefix='olefin').astype(np.float32)
numeric = meta[['Pressure/atm', 'Temperature/C', 'log_SC']].astype(np.float32)

# Use descriptor-only feature space for interpretability (Morgan FP bits aren't named)
with open(OUT / 'feature_names.json') as f:
    feature_names = json.load(f)

X_desc = np.hstack([
    react_descs, lig_descs, sol_descs,
    metal_dummies.values, olefin_dummies.values, numeric.values,
]).astype(np.float32)
y = meta['ddG'].astype(np.float32).values
scaffolds = meta['Scaffold type'].values

scaffold_classes = ['P,N type', 'binol type', 'double P type', 'ferrocene type', 'single P type']

# Train one LightGBM per scaffold; compute mean |SHAP| per feature
shap_table = {}
for sc in scaffold_classes:
    print(f"\nFitting + SHAP for: {sc}")
    mask = (scaffolds == sc)
    Xs, ys = X_desc[mask], y[mask]
    m = lgb.LGBMRegressor(n_estimators=300, num_leaves=63, learning_rate=0.05,
                            n_jobs=-1, random_state=42, verbose=-1)
    m.fit(Xs, ys)
    # Sample for SHAP if too large
    n_sample = min(2000, len(Xs))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(Xs), n_sample, replace=False)
    explainer = shap.TreeExplainer(m)
    sv = explainer.shap_values(Xs[idx])
    mean_abs = np.abs(sv).mean(axis=0)
    shap_table[sc] = mean_abs
    print(f"  Top 8 features for {sc}:")
    order = np.argsort(mean_abs)[::-1][:8]
    for i in order:
        print(f"    {feature_names[i]:35s}  |SHAP|={mean_abs[i]:.4f}")

# Build comparison DataFrame
shap_df = pd.DataFrame(shap_table, index=feature_names)
shap_df.to_csv(OUT / 'shap_per_scaffold.csv')

print("\n" + "="*70)
print("Cross-scaffold SHAP feature-importance correlation (Spearman)")
print("="*70)
corr = shap_df.corr(method='spearman')
print(corr.round(3))
corr.to_csv(OUT / 'shap_correlation.csv')

# Also save the rank correlations (more chemistry-meaningful than raw SHAP corr)
ranks = shap_df.rank(ascending=False)
rank_corr = ranks.corr(method='spearman')
print("\nRank-of-importance correlation:")
print(rank_corr.round(3))
rank_corr.to_csv(OUT / 'shap_rank_correlation.csv')

print(f"\nSaved {OUT}/shap_per_scaffold.csv, shap_correlation.csv, shap_rank_correlation.csv")
