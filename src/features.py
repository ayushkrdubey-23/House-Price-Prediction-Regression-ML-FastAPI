import pandas as pd
import numpy as np

# -------------------------------
# LOAD CLEAN DATA
# -------------------------------
df = pd.read_csv("data/houses_clean.csv")

# -------------------------------
# FEATURE 1: HOUSE AGE
# -------------------------------
df["HouseAge"] = 2025 - df["YearBuilt"]

# -------------------------------
# FEATURE 2: REMODEL AGE GAP
# -------------------------------
df["RemodAge"] = 2025 - df["YearRemodAdd"]

# -------------------------------
# FEATURE 3: TOTAL BATHROOMS
# -------------------------------
df["TotalBaths"] = df["FullBath"] + (0.5 * df["HalfBath"])

# -------------------------------
# FEATURE 4: ROOM DENSITY (important)
# -------------------------------
df["RoomDensity"] = df["TotRmsAbvGrd"] / df["GrLivArea"]

# -------------------------------
# FEATURE 5: GARAGE VALUE SCORE
# -------------------------------
df["GarageScore"] = df["GarageCars"] * df["GarageArea"]

# -------------------------------
# ENCODING (LABEL STYLE SIMPLE)
# -------------------------------
cat_cols = [
    "MSZoning", "Neighborhood", "BldgType",
    "HouseStyle", "KitchenQual", "ExterQual",
    "Foundation", "CentralAir", "PavedDrive", "HeatingQC"
]

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# -------------------------------
# FINAL CLEAN DATASET FOR MODEL
# -------------------------------
df_encoded.to_csv("data/houses_ml_ready.csv", index=False)

print("\n Feature Engineering Completed!")
print("Final shape:", df_encoded.shape)
print("Saved at: data/houses_ml_ready.csv")
