import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_validate, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

sns.set_theme(style="whitegrid")
os.makedirs("figures", exist_ok=True)

# 1. Load dataset and verify integrity
df = pd.read_csv("data/pubg_10k.csv")
print("Dataset shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print("Unique matchIds:", df["matchId"].nunique(), "| Unique groupIds:", df["groupId"].nunique())

# 2. Generate EDA figures (Figures 1-3)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sns.histplot(df["winPlacePerc"], bins=20, kde=True, color="#2b6cb0", ax=axes[0])
axes[0].axvline(df["winPlacePerc"].mean(), color="#c53030", linestyle="--", linewidth=1.5, label=f"Mean: {df['winPlacePerc'].mean():.3f}")
axes[0].axvline(df["winPlacePerc"].median(), color="#2f855a", linestyle="-.", linewidth=1.5, label=f"Median: {df['winPlacePerc'].median():.3f}")
axes[0].set_title("Distribution of Match Finish Percentile (winPlacePerc)")
axes[0].set_xlabel("winPlacePerc (0 = Last, 1 = First)")
axes[0].set_ylabel("Player-Match Count")
axes[0].legend()

top_modes = df["matchType"].value_counts().head(6)
sns.barplot(x=top_modes.values, y=top_modes.index, palette="Blues_d", ax=axes[1])
axes[1].set_title("Top 6 Match Modes in Sample (n = 10,000)")
axes[1].set_xlabel("Sample Count")
axes[1].set_ylabel("matchType")
plt.tight_layout()
plt.savefig("figures/figure1_target_and_modes.png", dpi=200)
plt.close()

skew_cols = ["walkDistance", "rideDistance", "damageDealt", "kills"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.flat, skew_cols):
    sns.histplot(df[col], bins=30, color="#3182ce", ax=ax)
    ax.set_title(f"{col} (Mean: {df[col].mean():.1f}, Median: {df[col].median():.1f}, Max: {df[col].max():.1f})")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("figures/figure2_skewed_features.png", dpi=200)
plt.close()

corr_cols = [
    "winPlacePerc", "walkDistance", "rideDistance", "swimDistance",
    "kills", "damageDealt", "DBNOs", "headshotKills", "killStreaks", "longestKill",
    "assists", "revives", "boosts", "heals", "weaponsAcquired",
    "matchDuration", "numGroups", "maxPlace"
]
plt.figure(figsize=(12, 10))
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, linewidths=0.4, annot_kws={"size": 7.5})
plt.title("Correlation Matrix of Final Numeric Gameplay Features")
plt.tight_layout()
plt.savefig("figures/figure3_correlation_heatmap.png", dpi=200)
plt.close()

# 3. Feature filtering & preprocessing
id_cols = ["Unnamed: 0", "Id", "groupId", "matchId"]
excluded_cols = ["killPlace", "rankPoints", "killPoints", "winPoints"]
df_main = df.drop(columns=[c for c in id_cols + excluded_cols if c in df.columns]).copy()

df_encoded = pd.get_dummies(df_main, columns=["matchType"], drop_first=True)
X = df_encoded.drop(columns=["winPlacePerc"])
y = df_encoded["winPlacePerc"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

# 4. Baseline & Untuned Models
models_untuned = {
    "Dummy Baseline (Mean)": (DummyRegressor(strategy="mean"), X_train, X_test),
    "Ridge Regression (Untuned)": (Ridge(alpha=1.0, random_state=42), X_train_scaled, X_test_scaled),
    "Random Forest (Untuned)": (RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1), X_train, X_test),
    "HistGradientBoosting (Untuned)": (HistGradientBoostingRegressor(random_state=42), X_train, X_test),
}

results = []
for name, (model, X_tr, X_te) in models_untuned.items():
    cv = cross_validate(model, X_tr, y_train, cv=5, scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"))
    model.fit(X_tr, y_train)
    raw_pred = model.predict(X_te)
    if "Ridge" in name:
        pct_out = ((raw_pred < 0) | (raw_pred > 1)).mean() * 100
        print(f"Ridge untuned outside [0,1]: {pct_out:.2f}% | unclipped Test MAE={mean_absolute_error(y_test, raw_pred):.4f}, R2={r2_score(y_test, raw_pred):.4f}")
    y_pred = np.clip(raw_pred, 0, 1)
    results.append({
        "Model": name,
        "CV_MAE": -cv["test_neg_mean_absolute_error"].mean(),
        "CV_RMSE": -cv["test_neg_root_mean_squared_error"].mean(),
        "CV_R2": cv["test_r2"].mean(),
        "Test_MAE": mean_absolute_error(y_test, y_pred),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "Test_R2": r2_score(y_test, y_pred),
    })

# 5. Hyperparameter Tuning (Training Set + 5-Fold CV Only)
ridge_cv = RidgeCV(alphas=np.logspace(-2, 3, 50), scoring="neg_mean_absolute_error", cv=5)
ridge_cv.fit(X_train_scaled, y_train)
best_ridge = Ridge(alpha=float(ridge_cv.alpha_), random_state=42)
print("Best Ridge alpha:", round(float(ridge_cv.alpha_), 4))

rf_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_distributions={
        "n_estimators": [150, 250],
        "max_depth": [14, 20, None],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5, 0.75, 1.0],
    },
    n_iter=10,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=-1,
)
rf_search.fit(X_train, y_train)
best_rf = rf_search.best_estimator_
print("Best RF params:", rf_search.best_params_)

hgb_search = RandomizedSearchCV(
    HistGradientBoostingRegressor(random_state=42),
    param_distributions={
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "max_depth": [4, 6, 8, None],
        "max_iter": [150, 250, 350],
        "min_samples_leaf": [15, 20, 35, 50],
        "l2_regularization": [0.0, 0.1, 1.0, 5.0],
    },
    n_iter=15,
    cv=5,
    scoring="neg_mean_absolute_error",
    random_state=42,
    n_jobs=-1,
)
hgb_search.fit(X_train, y_train)
best_hgb = hgb_search.best_estimator_
print("Best HGB params:", hgb_search.best_params_)

tuned_models = {
    "Ridge Regression (Tuned)": (best_ridge, X_train_scaled, X_test_scaled),
    "Random Forest (Tuned)": (best_rf, X_train, X_test),
    "HistGradientBoosting (Tuned)": (best_hgb, X_train, X_test),
}

tuned_preds = {}
for name, (model, X_tr, X_te) in tuned_models.items():
    cv = cross_validate(model, X_tr, y_train, cv=5, scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"))
    model.fit(X_tr, y_train)
    raw_pred = model.predict(X_te)
    if "Ridge" in name:
        pct_out = ((raw_pred < 0) | (raw_pred > 1)).mean() * 100
        print(f"Ridge tuned outside [0,1]: {pct_out:.2f}% | unclipped Test MAE={mean_absolute_error(y_test, raw_pred):.4f}, R2={r2_score(y_test, raw_pred):.4f}")
    y_pred = np.clip(raw_pred, 0, 1)
    tuned_preds[name] = y_pred
    results.append({
        "Model": name,
        "CV_MAE": -cv["test_neg_mean_absolute_error"].mean(),
        "CV_RMSE": -cv["test_neg_root_mean_squared_error"].mean(),
        "CV_R2": cv["test_r2"].mean(),
        "Test_MAE": mean_absolute_error(y_test, y_pred),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "Test_R2": r2_score(y_test, y_pred),
    })

# 6. Ablation Studies (with killPlace; without matchType)
df_with_kp = df.drop(columns=[c for c in id_cols + ["rankPoints", "killPoints", "winPoints"] if c in df.columns]).copy()
df_with_kp_enc = pd.get_dummies(df_with_kp, columns=["matchType"], drop_first=True)
X_kp = df_with_kp_enc.drop(columns=["winPlacePerc"])
y_kp = df_with_kp_enc["winPlacePerc"]
X_tr_kp, X_te_kp, y_tr_kp, y_te_kp = train_test_split(X_kp, y_kp, test_size=0.2, random_state=42)

hgb_kp = HistGradientBoostingRegressor(**hgb_search.best_params_, random_state=42)
cv_kp = cross_validate(hgb_kp, X_tr_kp, y_tr_kp, cv=5, scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"))
hgb_kp.fit(X_tr_kp, y_tr_kp)
y_pred_kp = np.clip(hgb_kp.predict(X_te_kp), 0, 1)
results.append({
    "Model": "Ablation: HistGB + killPlace",
    "CV_MAE": -cv_kp["test_neg_mean_absolute_error"].mean(),
    "CV_RMSE": -cv_kp["test_neg_root_mean_squared_error"].mean(),
    "CV_R2": cv_kp["test_r2"].mean(),
    "Test_MAE": mean_absolute_error(y_te_kp, y_pred_kp),
    "Test_RMSE": np.sqrt(mean_squared_error(y_te_kp, y_pred_kp)),
    "Test_R2": r2_score(y_te_kp, y_pred_kp),
})

non_mt_cols = [c for c in X_train.columns if not c.startswith("matchType_")]
hgb_no_mt = HistGradientBoostingRegressor(**hgb_search.best_params_, random_state=42)
cv_no_mt = cross_validate(hgb_no_mt, X_train[non_mt_cols], y_train, cv=5, scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"))
hgb_no_mt.fit(X_train[non_mt_cols], y_train)
y_pred_no_mt = np.clip(hgb_no_mt.predict(X_test[non_mt_cols]), 0, 1)
print(f"Ablation HistGB without matchType: CV_MAE={-cv_no_mt['test_neg_mean_absolute_error'].mean():.4f}, Test_MAE={mean_absolute_error(y_test, y_pred_no_mt):.4f}, Test_R2={r2_score(y_test, y_pred_no_mt):.4f}")

res_df = pd.DataFrame(results)
print("\n=== FINAL MODEL & ABLATION RESULTS ===")
print(res_df.round(4).to_string(index=False))

# 7. Save Results & Error Analysis Figures (Figures 4-6)
plot_rows = res_df[res_df["Model"].isin([
    "Dummy Baseline (Mean)",
    "Ridge Regression (Tuned)",
    "Random Forest (Tuned)",
    "HistGradientBoosting (Tuned)",
    "Ablation: HistGB + killPlace",
])].reset_index(drop=True)

short_labels = ["Dummy\nBaseline", "Ridge\n(Tuned)", "Random Forest\n(Tuned)", "HistGradBoost\n(Tuned)", "Ablation:\nHGB + killPlace"]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
x = np.arange(len(short_labels))
w = 0.35
axes[0].bar(x - w / 2, plot_rows["Test_MAE"], w, label="Test MAE", color="#3182ce")
axes[0].bar(x + w / 2, plot_rows["Test_RMSE"], w, label="Test RMSE", color="#dd6b20")
axes[0].set_xticks(x)
axes[0].set_xticklabels(short_labels, fontsize=9)
axes[0].set_ylabel("Error (Lower is Better)")
axes[0].set_title("Held-Out Test Error Comparison (MAE & RMSE)")
axes[0].legend()

colors = ["#a0aec0", "#4a5568", "#2b6cb0", "#2f855a", "#805ad5"]
axes[1].bar(x, np.maximum(0, plot_rows["Test_R2"]), color=colors)
axes[1].set_xticks(x)
axes[1].set_xticklabels(short_labels, fontsize=9)
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("Test R² Score (Higher is Better)")
axes[1].set_title("Held-Out Test R² Score Comparison")
for i, v in enumerate(plot_rows["Test_R2"]):
    axes[1].text(i, max(0, v) + 0.02, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/figure4_model_comparison.png", dpi=200)
plt.close()

pred_hgb = tuned_preds["HistGradientBoosting (Tuned)"]
residuals = y_test - pred_hgb
test_eval = df.loc[X_test.index, ["matchType", "winPlacePerc"]].copy()
test_eval["residual"] = residuals
test_eval["abs_err"] = np.abs(residuals)
top_mode_err = test_eval.groupby("matchType").agg(count=("abs_err", "count"), MAE=("abs_err", "mean")).sort_values("count", ascending=False).head(6)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].scatter(pred_hgb, residuals, alpha=0.25, s=12, color="#2f855a")
axes[0].axhline(0, color="#c53030", linestyle="--", linewidth=1.5)
axes[0].set_title("Tuned HistGradientBoosting: Predicted vs. Residuals")
axes[0].set_xlabel("Predicted winPlacePerc")
axes[0].set_ylabel("Residual (Actual - Predicted)")

sns.barplot(x=top_mode_err["MAE"].values, y=top_mode_err.index, palette="Oranges_d", ax=axes[1])
axes[1].axvline(0.0916, color="#2b6cb0", linestyle="--", linewidth=1.3, label="Overall Test MAE (0.0916)")
axes[1].set_title("Tuned HistGradientBoosting Test MAE by Top Match Modes")
axes[1].set_xlabel("Test MAE (Lower is Better)")
axes[1].set_ylabel("matchType")
axes[1].legend()
plt.tight_layout()
plt.savefig("figures/figure5_error_analysis.png", dpi=200)
plt.close()

perm = permutation_importance(best_hgb, X_test, y_test, n_repeats=15, random_state=42, scoring="neg_mean_absolute_error", n_jobs=-1)
perm_top = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False).head(10).sort_values(ascending=True)
rf_top = pd.Series(best_rf.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(10).sort_values(ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
axes[0].barh(perm_top.index, perm_top.values, color="#2f855a")
axes[0].set_title("Top 10 Permutation Importances (Tuned HistGB)")
axes[0].set_xlabel("Mean MAE Increase When Permuted")

axes[1].barh(rf_top.index, rf_top.values, color="#2b6cb0")
axes[1].set_title("Top 10 Gini Importances (Tuned Random Forest)")
axes[1].set_xlabel("Mean Decrease in Impurity")
plt.tight_layout()
plt.savefig("figures/figure6_feature_importances.png", dpi=200)
plt.close()
print("Saved all 6 figures into figures/.")
