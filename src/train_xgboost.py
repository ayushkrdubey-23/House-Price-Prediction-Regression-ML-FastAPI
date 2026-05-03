import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from xgboost import XGBRegressor

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data/houses_clean.csv")

X = df.drop(["SalePrice", "LogPrice"], axis=1, errors="ignore")
y = df["SalePrice"]

# -------------------------------
# COLUMN TYPES
# -------------------------------
cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(exclude=["object"]).columns

# -------------------------------
# PREPROCESSING
# -------------------------------
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

# -------------------------------
# MODEL
# -------------------------------
xgb_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    ))
])

# -------------------------------
# SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# TRAIN
# -------------------------------
print("Training XGBoost model...")
xgb_model.fit(X_train, y_train)

# -------------------------------
# PREDICT
# -------------------------------
y_pred = xgb_model.predict(X_test)

# -------------------------------
# EVALUATE
# -------------------------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n XGBoost Results:")
print("MAE :", mae)
print("RMSE:", rmse)
print("R2  :", r2)

# -------------------------------
# SAVE MODEL
# -------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(xgb_model, "models/xgboost_model.pkl")

print("\n XGBoost model saved!")
