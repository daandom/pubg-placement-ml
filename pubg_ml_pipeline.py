import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="whitegrid")
os.makedirs("figures", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/pubg_10k.csv")
print("Dataset shape:", df.shape)
print("Total missing values:", int(df.isnull().sum().sum()))

# 2. Exploratory Visual Analysis (Part 3)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sns.histplot(df["winPlacePerc"], bins=20, kde=True, color="#2b6cb0", ax=axes[0])
axes[0].axvline(df["winPlacePerc"].mean(), color="#c53030", linestyle="--", linewidth=1.5, label=f"Mean: {df['winPlacePerc'].mean():.3f}")
axes[0].axvline(df["winPlacePerc"].median(), color="#2f855a", linestyle="-.", linewidth=1.5, label=f"Median: {df['winPlacePerc'].median():.3f}")
axes[0].set_title("Distribution of Match Finish Percentile (winPlacePerc)")
axes[0].set_xlabel("winPlacePerc (0 = Last, 1 = First)")
axes[0].set_ylabel("Player-Match Count")
axes[0].legend()

top_modes = df["matchType"].value_counts().head(6)
sns.barplot(x=top_modes.values, y=top_modes.index, hue=top_modes.index, palette="Blues_d", legend=False, ax=axes[1])
axes[1].set_title("Top 6 Match Modes in Sample (n = 10,000)")
axes[1].set_xlabel("Sample Count")
axes[1].set_ylabel("matchType")
plt.tight_layout()
plt.savefig("figures/part3_plot1_target_and_modes.png", dpi=200)
plt.close()

skew_cols = ["walkDistance", "rideDistance", "damageDealt", "kills"]
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.flat, skew_cols):
    sns.histplot(df[col], bins=30, color="#3182ce", ax=ax)
    ax.set_title(f"{col} (Mean: {df[col].mean():.1f}, Median: {df[col].median():.1f}, Max: {df[col].max():.1f})")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig("figures/part3_plot2_skewed_features.png", dpi=200)
plt.close()

corr_cols = [
    "winPlacePerc", "walkDistance", "rideDistance", "swimDistance",
    "kills", "damageDealt", "DBNOs", "boosts", "heals", "weaponsAcquired", "matchDuration"
]
plt.figure(figsize=(10, 8))
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, linewidths=0.5)
plt.title("Correlation Matrix of Key PUBG Gameplay Features")
plt.tight_layout()
plt.savefig("figures/part3_plot3_correlation_heatmap.png", dpi=200)
plt.close()

# 3. Preprocessing
drop_cols = [c for c in ["Unnamed: 0", "Id", "groupId", "matchId"] if c in df.columns]
df_clean = df.drop(columns=drop_cols).copy()
df_encoded = pd.get_dummies(df_clean, columns=["matchType"], drop_first=True)

X = df_encoded.drop(columns=["winPlacePerc"])
y = df_encoded["winPlacePerc"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize numeric features for Ridge Regression (fit on X_train only)
num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

# 4. Model Training & Evaluation (Parts 4 & 5)
models = {
    "Ridge Regression": (Ridge(alpha=1.0, random_state=42), X_train_scaled, X_test_scaled),
    "Random Forest Regressor": (RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1), X_train, X_test),
    "HistGradientBoosting Regressor": (HistGradientBoostingRegressor(random_state=42), X_train, X_test),
}

results = []
preds = {}
for name, (model, X_tr, X_te) in models.items():
    cv = cross_validate(
        model, X_tr, y_train, cv=5,
        scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2")
    )
    model.fit(X_tr, y_train)
    y_pred = np.clip(model.predict(X_te), 0, 1)
    preds[name] = y_pred
    results.append({
        "Model": name,
        "CV_MAE": -cv["test_neg_mean_absolute_error"].mean(),
        "CV_RMSE": -cv["test_neg_root_mean_squared_error"].mean(),
        "CV_R2": cv["test_r2"].mean(),
        "Test_MAE": mean_absolute_error(y_test, y_pred),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "Test_R2": r2_score(y_test, y_pred),
    })

res_df = pd.DataFrame(results)
print("\nModel Evaluation Summary:")
print(res_df.round(4).to_string(index=False))

# 5. Results Visualizations (Part 5)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(len(res_df))
width = 0.35
axes[0].bar(x - width / 2, res_df["Test_MAE"], width, label="Test MAE", color="#3182ce")
axes[0].bar(x + width / 2, res_df["Test_RMSE"], width, label="Test RMSE", color="#dd6b20")
axes[0].set_xticks(x)
axes[0].set_xticklabels(["Ridge", "Random Forest", "HistGradBoost"])
axes[0].set_ylabel("Error (Lower is Better)")
axes[0].set_title("Test Error Comparison (MAE & RMSE)")
axes[0].legend()

axes[1].bar(["Ridge", "Random Forest", "HistGradBoost"], res_df["Test_R2"], color=["#4a5568", "#2b6cb0", "#2f855a"])
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("R² Score (Higher is Better)")
axes[1].set_title("Test R² Score Comparison")
for i, v in enumerate(res_df["Test_R2"]):
    axes[1].text(i, v + 0.02, f"{v:.4f}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/part5_plot4_model_comparison.png", dpi=200)
plt.close()

rf_model = models["Random Forest Regressor"][0]
fi = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(10)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].scatter(y_test, preds["Ridge Regression"], alpha=0.25, s=12, color="#4a5568")
axes[0].plot([0, 1], [0, 1], "r--", lw=1.5)
axes[0].set_title(f"Ridge: Actual vs. Predicted (R²={res_df.loc[0, 'Test_R2']:.3f})")
axes[0].set_xlabel("Actual winPlacePerc")
axes[0].set_ylabel("Predicted winPlacePerc")

axes[1].scatter(y_test, preds["HistGradientBoosting Regressor"], alpha=0.25, s=12, color="#2f855a")
axes[1].plot([0, 1], [0, 1], "r--", lw=1.5)
axes[1].set_title(f"HistGradBoost: Actual vs. Predicted (R²={res_df.loc[2, 'Test_R2']:.3f})")
axes[1].set_xlabel("Actual winPlacePerc")
axes[1].set_ylabel("Predicted winPlacePerc")

fi_sorted = fi.sort_values(ascending=True)
axes[2].barh(fi_sorted.index, fi_sorted.values, color="#2b6cb0")
axes[2].set_title("Top 10 Feature Importances (Random Forest)")
axes[2].set_xlabel("Importance")
plt.tight_layout()
plt.savefig("figures/part5_plot5_predictions_and_importance.png", dpi=200)
plt.close()
