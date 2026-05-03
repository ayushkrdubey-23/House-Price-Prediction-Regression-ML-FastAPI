import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data/houses_clean.csv")

# -------------------------------
# SPLIT FEATURES / TARGET
# -------------------------------
X = df.drop(["SalePrice", "LogPrice"], axis=1, errors="ignore")
y = df["SalePrice"]

# -------------------------------
# IDENTIFY COLUMN TYPES
# -------------------------------
cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(exclude=["object"]).columns

# -------------------------------
# PREPROCESSING
# -------------------------------
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, num_cols),
    ("cat", categorical_pipeline, cat_cols)
])

# -------------------------------
# MODELS
# -------------------------------
lr_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=200, random_state=42))
])

# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# TRAIN MODELS
# -------------------------------
print("Training Linear Regression...")
lr_model.fit(X_train, y_train)

print("Training Random Forest...")
rf_model.fit(X_train, y_train)

# -------------------------------
# PREDICTIONS
# -------------------------------
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# -------------------------------
# EVALUATION FUNCTION
# -------------------------------
def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n{name} Results:")
    print("MAE :", mae)
    print("RMSE:", rmse)
    print("R2  :", r2)

    return rmse

# -------------------------------
# RESULTS
# -------------------------------
lr_rmse = evaluate("Linear Regression", y_test, lr_pred)
rf_rmse = evaluate("Random Forest", y_test, rf_pred)

# -------------------------------
# SAVE BEST MODEL
# -------------------------------
os.makedirs("models", exist_ok=True)

best_model = rf_model if rf_rmse < lr_rmse else lr_model

joblib.dump(best_model, "models/best_model.pkl")

print("\n Best model saved in models/best_model.pkl")


