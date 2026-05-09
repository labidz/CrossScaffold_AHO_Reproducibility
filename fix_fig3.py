"""Regenerate fig3 with annotation alignment fixed."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import seaborn as sns

OUT = Path('results')
FIGS = Path('figures')

mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 12,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.dpi': 110, 'savefig.dpi': 300, 'axes.linewidth': 1.0,
    'axes.spines.top': False, 'axes.spines.right': False,
})

scaffold_classes = ['P,N type', 'binol type', 'double P type', 'ferrocene type', 'single P type']
scaffold_short = ['P,N', 'BINOL', 'di-P', 'Fc', 'mono-P']

shap_df = pd.read_csv(OUT / 'shap_per_scaffold.csv', index_col=0)
shap_df.columns = scaffold_short

# Top features: union of top-6 from each scaffold
top_feats = set()
for sc in scaffold_short:
    top_feats |= set(shap_df[sc].sort_values(ascending=False).head(6).index.tolist())
top_feats = list(top_feats)

heat = shap_df.loc[top_feats]
heat_norm = heat.div(heat.max(axis=0), axis=1)

# Order rows by global importance — apply SAME ordering to both
ordering = heat_norm.sum(axis=1).sort_values(ascending=False).index
heat_norm = heat_norm.loc[ordering]
heat = heat.loc[ordering]  # FIX: keep annotations aligned

fig, ax = plt.subplots(figsize=(6.5, max(4, 0.32*len(top_feats))))
sns.heatmap(heat_norm, annot=heat.round(3), fmt='.3f',
             cmap='YlOrRd', cbar_kws={'label': 'normalized |SHAP|'},
             linewidths=0.4, linecolor='white', ax=ax,
             annot_kws={'fontsize': 7})
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_title('Per-scaffold SHAP feature importance (cells = normalized within scaffold; numbers = raw mean |SHAP|)',
              loc='left', fontweight='bold', fontsize=9.5)
plt.tight_layout()
plt.savefig(FIGS / 'fig3_shap_heatmap.png', bbox_inches='tight')
plt.savefig(FIGS / 'fig3_shap_heatmap.pdf', bbox_inches='tight')
plt.close()
print("Regenerated fig3_shap_heatmap with corrected annotations")

# Verify by checking a few cells
print("\nVerification (BINOL column from CSV):")
print(shap_df['BINOL'].sort_values(ascending=False).head(3))
print("\nVerification (BINOL column from heat after reordering):")
print(heat['BINOL'].head(3))
