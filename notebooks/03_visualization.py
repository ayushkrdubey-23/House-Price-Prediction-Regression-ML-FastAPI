import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split

# -------------------------------
# SET STYLE
# -------------------------------
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10,6)

os.makedirs("outputs", exist_ok=True)

# -------------------------------
# LOAD DATA + MODEL
# -------------------------------
df = pd.read_csv("data/houses_clean.csv")
model = joblib.load("models/best_model.pkl")

X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_pred = model.predict(X_test)

# -------------------------------
# 1. ACTUAL vs PREDICTED (CLEAN)
# -------------------------------
plt.figure()

sns.scatterplot(x=y_test, y=y_pred, color="dodgerblue", alpha=0.7)

# Perfect prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color='red',
    linestyle='--',
    label="Perfect Prediction"
)

plt.title("Actual vs Predicted House Prices", fontsize=14)
plt.xlabel("Actual Price", fontsize=12)
plt.ylabel("Predicted Price", fontsize=12)
plt.legend()

plt.savefig("outputs/actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.close()

# -------------------------------
# 2. RESIDUAL DISTRIBUTION (CLEAR)
# -------------------------------
residuals = y_test - y_pred

plt.figure()

sns.histplot(residuals, kde=True, color="purple", bins=30)

plt.title("Error Distribution (Residuals)", fontsize=14)
plt.xlabel("Prediction Error", fontsize=12)

plt.savefig("outputs/residual_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

# -------------------------------
# 3. RESIDUAL SCATTER (INSIGHT)
# -------------------------------
plt.figure()

sns.scatterplot(x=y_pred, y=residuals, color="green", alpha=0.7)

plt.axhline(0, color='red', linestyle='--')

plt.title("Residuals vs Predicted Prices", fontsize=14)
plt.xlabel("Predicted Price", fontsize=12)
plt.ylabel("Error", fontsize=12)

plt.ylim(-3000, 3000)

plt.savefig("outputs/residual_scatter.png", dpi=300, bbox_inches="tight")
plt.close()

print(" Clean & professional visualizations saved!")
