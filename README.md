# Cross-Scaffold Transferability of Interpretable Descriptors for Enantioselectivity Prediction

Reproducibility package for:
> "Cross-Scaffold Transferability of Interpretable Descriptors for Enantioselectivity
> Prediction in Asymmetric Olefin Hydrogenation: A Machine Learning Analysis of 12,619
> Literature Reactions" — submitted to *Tetrahedron Letters*.

## Overview

This repository contains all code and intermediate results required to reproduce the
analysis. The underlying dataset (`AHO-Dataset.zip`) is from Xu, L.-C. et al.
*Angew. Chem. Int. Ed.* **2021**, *60*, 22804 and is fetched from the original
authors' GitHub at https://github.com/licheng-xu-echo/AHO

## Headline result

| Validation                | MAE (kcal mol⁻¹) | R²            | Spearman ρ    |
|---------------------------|------------------|---------------|---------------|
| 5-fold CV (within data)   | 0.45 ± 0.01      | 0.63 ± 0.02   | 0.80 ± 0.01   |
| Within-scaffold (5-fold)  | 0.38 – 0.47      | 0.58 – 0.71   | 0.77 – 0.84   |
| **Leave-one-scaffold-out**| **0.79 – 1.01**  | **−0.31 – 0.06** | **0.20 – 0.30** |

Within-scaffold prediction works well; cross-scaffold transfer fails. SHAP analysis
shows each scaffold class possesses a distinct dominant-descriptor fingerprint
(see `figures/`).

## Reproduction

```bash
pip install -r requirements.txt
git clone https://github.com/licheng-xu-echo/AHO.git
unzip AHO/AHO-Dataset.zip -d AHO/
python featurize.py            # 1–2 min
python experiments.py          # 5-fold CV (~3 min)
python experiments_loso.py     # LOSO (~3 min)
python experiments_within.py   # Within-scaffold CV (~2 min)
python shap_analysis.py        # SHAP feature attributions
python make_figures.py         # All 4 paper figures
```

Outputs:
- `results/exp1_cv.json`, `exp2_loso.json`, `exp3_within_scaffold.json` — performance metrics
- `results/shap_per_scaffold.csv` — per-scaffold mean |SHAP| per descriptor
- `results/shap_rank_correlation.csv` — cross-scaffold rank correlation matrix
- `figures/*.{png,pdf}` — all four paper figures

## License
Code: MIT. Data: as per Xu et al. (2021) original release.
