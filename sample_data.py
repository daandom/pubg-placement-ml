import pandas as pd

# Load full Kaggle train_V2.csv dataset
df = pd.read_csv("train_V2.csv")

# Drop rows with missing target values before sampling
df = df.dropna(subset=["winPlacePerc"])

# Take a reproducible 10,000-row sample
sample_10k = df.sample(n=10000, random_state=42)
sample_10k.to_csv("data/pubg_10k.csv", index=False)
print("Saved data/pubg_10k.csv with shape:", sample_10k.shape)
