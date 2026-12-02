# Predicting Battle Royale Match Placement in PUBG Using Supervised Machine Learning

**Author:** Daniel Andom  
**Course:** ITCS 3246  

## Overview
This repository contains the data sampling script, exploratory data analysis, preprocessing pipeline, and supervised machine learning models used to predict relative match placement (`winPlacePerc`) in *PlayerUnknown's Battlegrounds (PUBG)*.

## Dataset
- **Source:** Kaggle — *PUBG Finish Placement Prediction* (`train_V2.csv`, 4,446,966 rows × 29 columns)
- **Project Subset (`data/pubg_10k.csv`):** Reproducible 10,000-row random sample (`random_state=42`) with zero missing values.
- **Target Variable:** `winPlacePerc` (continuous percentile from `0.0` for last place to `1.0` for first place).

## Models & Results Summary (80/20 Train-Test Split, 5-Fold CV)
| Model | 5-Fold CV MAE | 5-Fold CV RMSE | 5-Fold CV R² | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge Regression | 0.0906 | 0.1251 | 0.8355 | 0.0830 | 0.1137 | 0.8584 |
| Random Forest Regressor | 0.0700 | 0.1008 | 0.8931 | 0.0680 | 0.0969 | 0.8971 |
| HistGradientBoosting Regressor | 0.0644 | 0.0918 | 0.9114 | **0.0632** | **0.0891** | **0.9129** |

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
'''
