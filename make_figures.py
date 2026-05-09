"""Generate publication-quality figures for the Tetrahedron Letters paper."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import seaborn as sns

OUT = Path('results')
FIGS = Path('figures')
FIGS.mkdir(exist_ok=True)

# Publication style
mpl.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 110,
    'savefig.dpi': 300,
    'axes.linewidth': 1.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Load all results
with open(OUT / 'exp1_cv.json') as f:
    exp1 = json.load(f)
with open(OUT / 'exp2_loso.json') as f:
    exp2 = json.load(f)
with open(OUT / 'exp3_within_scaffold.json') as f:
    exp3 = json.load(f)

scaffold_classes = ['P,N type', 'binol type', 'double P type', 'ferrocene type', 'single P type']
scaffold_short = ['P,N', 'BINOL', 'di-P', 'Fc', 'mono-P']

meta = pd.read_parquet('meta.parquet')

# ============================================================
# Figure 1: Dataset composition + ee/ddG distributions
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))

# 1A: scaffold composition
counts = meta['Scaffold type'].value_counts()
keep = counts[counts.index.isin(scaffold_classes)]
keep = keep.reindex(scaffold_classes)
colors = sns.color_palette('Set2', len(scaffold_classes))
axes[0].bar(scaffold_short, keep.values, color=colors, edgecolor='black', linewidth=0.6)
axes[0].set_ylabel('# reactions')
axes[0].set_title('a. Ligand scaffold distribution', loc='left', fontweight='bold')
for i, v in enumerate(keep.values):
    axes[0].text(i, v + 50, str(int(v)), ha='center', fontsize=8)

# 1B: ee distribution
axes[1].hist(meta['ee'].values * 100, bins=40, color='#4C72B0',
              edgecolor='black', linewidth=0.4, alpha=0.85)
axes[1].set_xlabel('ee (%)')
axes[1].set_ylabel('# reactions')
axes[1].set_title('b. Enantioselectivity distribution', loc='left', fontweight='bold')
axes[1].axvline(meta['ee'].median()*100, color='red', linestyle='--', linewidth=1, label=f"median = {meta['ee'].median()*100:.0f}%")
axes[1].legend(frameon=False)

# 1C: ddG vs ee transformation
sns.scatterplot(x=meta['ee'].values * 100, y=meta['ddG'].values, ax=axes[2],
                 alpha=0.15, s=8, color='#55A868', edgecolor='none')
axes[2].set_xlabel('ee (%)')
axes[2].set_ylabel(r'$\Delta\Delta G^{\ddagger}$ (kcal mol$^{-1}$)')
axes[2].set_title(r'c. $\Delta\Delta G^{\ddagger}$ vs ee (modeling target)', loc='left', fontweight='bold')

plt.tight_layout()
plt.savefig(FIGS / 'fig1_dataset.png', bbox_inches='tight')
plt.savefig(FIGS / 'fig1_dataset.pdf', bbox_inches='tight')
plt.close()
print("Saved fig1_dataset")

# ============================================================
# Figure 2: HEADLINE — Within-scaffold vs LOSO performance
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Build comparison frame
within = []
loso = []
for sc, sc_short in zip(scaffold_classes, scaffold_short):
    w = exp3[sc]
    l = exp2['full'][sc]['LightGBM']
    within.append({
        'scaffold': sc_short,
        'MAE': w['MAE_mean'], 'MAE_err': w['MAE_std'],
        'R2': w['R2_mean'], 'R2_err': w['R2_std'],
        'Spearman': w['Spearman_mean'], 'Spearman_err': w['Spearman_std'],
    })
    loso.append({
        'scaffold': sc_short,
        'MAE': l['MAE'], 'MAE_err': 0,
        'R2': l['R2'], 'R2_err': 0,
        'Spearman': l['Spearman'], 'Spearman_err': 0,
    })
within = pd.DataFrame(within)
loso = pd.DataFrame(loso)

x = np.arange(len(scaffold_short))
w = 0.36

# 2A: MAE comparison
axes[0].bar(x - w/2, within['MAE'], w, yerr=within['MAE_err'], capsize=3,
            color='#3F8ACA', edgecolor='black', linewidth=0.6, label='Within-scaffold (5-fold CV)')
axes[0].bar(x + w/2, loso['MAE'], w,
            color='#E0884C', edgecolor='black', linewidth=0.6, label='Leave-one-scaffold-out')
axes[0].set_xticks(x); axes[0].set_xticklabels(scaffold_short)
axes[0].set_ylabel(r'MAE  (kcal mol$^{-1}$)')
axes[0].set_title('a. Mean absolute error', loc='left', fontweight='bold')
axes[0].legend(frameon=False, loc='upper left')
axes[0].axhline(meta['ddG'].std(), color='gray', linestyle=':', linewidth=1)
axes[0].text(4.6, meta['ddG'].std()+0.02, f'σ(ddG)={meta["ddG"].std():.2f}',
              fontsize=8, color='gray')

# 2B: R^2 comparison
axes[1].bar(x - w/2, within['R2'], w, yerr=within['R2_err'], capsize=3,
            color='#3F8ACA', edgecolor='black', linewidth=0.6, label='Within-scaffold')
axes[1].bar(x + w/2, loso['R2'], w,
            color='#E0884C', edgecolor='black', linewidth=0.6, label='LOSO')
axes[1].set_xticks(x); axes[1].set_xticklabels(scaffold_short)
axes[1].set_ylabel(r'$R^{2}$')
axes[1].set_title('b. Coefficient of determination', loc='left', fontweight='bold')
axes[1].axhline(0, color='black', linewidth=0.6)
axes[1].set_ylim(-0.5, 0.85)
axes[1].legend(frameon=False, loc='upper right')

plt.tight_layout()
plt.savefig(FIGS / 'fig2_within_vs_loso.png', bbox_inches='tight')
plt.savefig(FIGS / 'fig2_within_vs_loso.pdf', bbox_inches='tight')
plt.close()
print("Saved fig2_within_vs_loso")

# ============================================================
# Figure 3: Per-scaffold SHAP — top features per scaffold
# ============================================================
shap_df = pd.read_csv(OUT / 'shap_per_scaffold.csv', index_col=0)
shap_df.columns = scaffold_short  # rename

# Take top features (union of top-6 from each scaffold)
top_feats = set()
for sc in scaffold_short:
    top_feats |= set(shap_df[sc].sort_values(ascending=False).head(6).index.tolist())
top_feats = list(top_feats)
heat = shap_df.loc[top_feats]
# Normalize within each scaffold for visualization
heat_norm = heat.div(heat.max(axis=0), axis=1)
# Order rows by global importance
heat_norm = heat_norm.loc[heat_norm.sum(axis=1).sort_values(ascending=False).index]

fig, ax = plt.subplots(figsize=(6.5, max(4, 0.32*len(top_feats))))
sns.heatmap(heat_norm, annot=heat.round(3), fmt='.3f',
             cmap='YlOrRd', cbar_kws={'label': 'normalized |SHAP|'},
             linewidths=0.4, linecolor='white', ax=ax,
             annot_kws={'fontsize': 7})
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_title('c. Per-scaffold SHAP feature importance (annotation = raw mean |SHAP|)',
              loc='left', fontweight='bold', fontsize=10)
plt.tight_layout()
plt.savefig(FIGS / 'fig3_shap_heatmap.png', bbox_inches='tight')
plt.savefig(FIGS / 'fig3_shap_heatmap.pdf', bbox_inches='tight')
plt.close()
print("Saved fig3_shap_heatmap")

# ============================================================
# Figure 4: Cross-scaffold SHAP rank correlation matrix
# ============================================================
corr = pd.read_csv(OUT / 'shap_rank_correlation.csv', index_col=0)
corr.index = scaffold_short
corr.columns = scaffold_short

fig, ax = plt.subplots(figsize=(5.4, 4.6))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
             vmin=0.4, vmax=1.0, mask=mask,
             linewidths=0.6, linecolor='white',
             cbar_kws={'label': 'Spearman ρ'}, ax=ax,
             annot_kws={'fontsize': 11})
ax.set_title('d. Cross-scaffold rank correlation of SHAP feature importance',
              loc='left', fontweight='bold', fontsize=10)
plt.tight_layout()
plt.savefig(FIGS / 'fig4_shap_correlation.png', bbox_inches='tight')
plt.savefig(FIGS / 'fig4_shap_correlation.pdf', bbox_inches='tight')
plt.close()
print("Saved fig4_shap_correlation")

# ============================================================
# Summary CSV/table for paper
# ============================================================
summary = []
for sc, sc_short in zip(scaffold_classes, scaffold_short):
    w = exp3[sc]
    l = exp2['full'][sc]['LightGBM']
    summary.append({
        'Scaffold': sc_short,
        'N': w['N'],
        'Within_MAE': f"{w['MAE_mean']:.3f} ± {w['MAE_std']:.3f}",
        'Within_R2': f"{w['R2_mean']:.3f} ± {w['R2_std']:.3f}",
        'Within_Spearman': f"{w['Spearman_mean']:.3f} ± {w['Spearman_std']:.3f}",
        'LOSO_MAE': f"{l['MAE']:.3f}",
        'LOSO_R2': f"{l['R2']:.3f}",
        'LOSO_Spearman': f"{l['Spearman']:.3f}",
    })
summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUT / 'table_summary.csv', index=False)
print("\nSummary table:")
print(summary_df.to_string(index=False))

# Save list of figure files
print(f"\nFigures saved in {FIGS}/:")
for p in sorted(FIGS.glob('*')):
    print(f"  {p.name}  ({p.stat().st_size//1024} KB)")
