# Predicting Battle Royale Match Placement in PUBG Using Supervised Machine Learning

**Author:** Daniel Andom  
**Course:** ITCS 3246  

## Overview
This repository contains a reproducible supervised machine learning pipeline for predicting relative finish placement (`winPlacePerc`) in *PlayerUnknown's Battlegrounds* (PUBG) from in-match gameplay telemetry. After removing identifiers, pre-computed matchmaking ratings, and post-match rank leakage (`killPlace`), the project benchmarks a mean baseline, L2-regularized Ridge Regression, Random Forest Regression, and Histogram-Based Gradient Boosting (`HistGradientBoostingRegressor`), alongside controlled ablation and error analyses.

## Dataset
- **Source:** Kaggle — *PUBG Finish Placement Prediction* (`train_V2.csv`, 4,446,966 rows × 29 columns; ~700 MB, excluded from Git via `.gitignore`).
- **Included Subset (`data/pubg_10k.csv`):** Reproducible 10,000-row random sample (`random_state=42`) with `0` missing values and `0` duplicate rows.
- **Target Variable:** `winPlacePerc` (continuous percentile from `0.0` for last place to `1.0` for first place).
- **Modeling Features:** 21 raw gameplay and match-context features (33 features after one-hot encoding `matchType`), deliberately excluding `Unnamed: 0`, `Id`, `groupId`, `matchId`, post-match rank `killPlace`, and pre-computed skill ratings (`rankPoints`, `killPoints`, `winPoints`).

## Repository Structure
```text
pubg-placement-ml/
├── README.md                                  # Project overview, methodology, setup, and results
├── requirements.txt                           # Python package dependencies
├── .gitignore                                 # Excludes raw Kaggle CSVs and Python cache files
├── sample_data.py                             # Reproducible 10,000-row sampler from train_V2.csv
├── pubg_ml_pipeline.py                        # End-to-end EDA, tuning, training, ablation, and plotting script
├── data/
│   └── pubg_10k.csv                           # Reproducible 10,000-row dataset used in experiments
└── figures/
    ├── figure1_target_and_modes.png           # Target distribution and top 6 match modes
    ├── figure2_skewed_features.png            # Skewed gameplay feature distributions
    ├── figure3_correlation_heatmap.png        # Correlation matrix of final numeric predictors
    ├── figure4_model_comparison.png           # Test MAE, RMSE, and R² comparison
    ├── figure5_error_analysis.png             # Residual diagnostics and per-mode Test MAE
    └── figure6_feature_importances.png        # HistGB permutation vs. Random Forest Gini importance
