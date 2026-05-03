import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -------------------------------
# CREATE OUTPUT FOLDER
# -------------------------------
os.makedirs("outputs", exist_ok=True)

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data/houses.csv")

print("Shape:", df.shape)
print(df.head())

# -------------------------------
# BASIC CHECKS
# -------------------------------
print("\nMissing Values:\n", df.isnull().sum())
print("\nStats:\n", df.describe())

sns.set_style("whitegrid")

# -------------------------------
# TOP CORRELATION WITH SALE PRICE
# -------------------------------
corr = df.corr(numeric_only=True)["SalePrice"].sort_values(ascending=False)

plt.figure(figsize=(8,6))
corr.drop("SalePrice").head(10).plot(kind="barh", color="teal")

plt.title("Top Features Affecting House Price")
plt.xlabel("Correlation")
plt.ylabel("Features")

plt.savefig("outputs/top_price_features.png", dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(14,10))
sns.heatmap(
    df.corr(numeric_only=True),
    cmap="coolwarm",
    annot=True,
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap (Improved)")
plt.savefig("outputs/correlation_heatmap_clean.png", dpi=300, bbox_inches="tight")
plt.close()

# -------------------------------
# 2. PRICE DISTRIBUTION
# -------------------------------
plt.figure(figsize=(10,6))
sns.histplot(df["SalePrice"], kde=True, color="royalblue")
plt.title("House Price Distribution")

plt.savefig("outputs/price_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# -------------------------------
# 3. LOG TRANSFORMATION
# -------------------------------
df["LogPrice"] = np.log1p(df["SalePrice"])

plt.figure(figsize=(10,6))
sns.histplot(df["LogPrice"], kde=True, color="green")
plt.title("Log Price Distribution")

plt.savefig("outputs/log_price_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# -------------------------------
# 4. OUTLIER REMOVAL
# -------------------------------
q99_area = df["GrLivArea"].quantile(0.99)
q99_lot = df["LotArea"].quantile(0.99)

df_clean = df[
    (df["GrLivArea"] < q99_area) &
    (df["LotArea"] < q99_lot)
]

print("After cleaning:", df_clean.shape)

# -------------------------------
# SAVE CLEAN DATA
# -------------------------------
df_clean.to_csv("data/houses_clean.csv", index=False)

print("Clean dataset saved!")