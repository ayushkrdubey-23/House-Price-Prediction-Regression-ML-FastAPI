import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

df = pd.DataFrame({
    "LotArea": np.random.randint(3000, 15000, n),
    "OverallQual": np.random.randint(1, 10, n),
    "OverallCond": np.random.randint(1, 10, n),
    "YearBuilt": np.random.randint(1950, 2020, n),
    "YearRemodAdd": np.random.randint(1950, 2020, n),
    "TotalBsmtSF": np.random.randint(300, 2000, n),
    "GrLivArea": np.random.randint(500, 4000, n),
    "FullBath": np.random.randint(1, 3, n),
    "HalfBath": np.random.randint(0, 2, n),
    "TotRmsAbvGrd": np.random.randint(3, 10, n),
    "Fireplaces": np.random.randint(0, 3, n),
    "GarageCars": np.random.randint(0, 3, n),
    "GarageArea": np.random.randint(0, 800, n),
    "MSZoning": np.random.choice(["RL", "RM", "RH"], n),
    "Neighborhood": np.random.choice(["A", "B", "C", "D"], n),
    "BldgType": np.random.choice(["1Fam", "2FmCon", "Duplex"], n),
    "HouseStyle": np.random.choice(["1Story", "2Story"], n),
    "Exterior1st": np.random.choice(["VinylSd", "MetalSd"], n),
    "KitchenQual": np.random.choice(["Ex", "Gd", "TA"], n),
    "ExterQual": np.random.choice(["Ex", "Gd", "TA"], n),
    "Foundation": np.random.choice(["PConc", "CBlock"], n),
    "CentralAir": np.random.choice(["Y", "N"], n),
    "PavedDrive": np.random.choice(["Y", "N"], n),
    "HeatingQC": np.random.choice(["Ex", "Gd", "TA"], n),
})

# 🔥 Create realistic price formula (IMPORTANT)
df["SalePrice"] = (
    df["LotArea"] * 10 +
    df["OverallQual"] * 15000 +
    df["GrLivArea"] * 50 +
    df["GarageCars"] * 10000 +
    np.random.randint(0, 20000, n)
)

df.to_csv("data/houses.csv", index=False)

print("Dataset created successfully:", df.shape)
