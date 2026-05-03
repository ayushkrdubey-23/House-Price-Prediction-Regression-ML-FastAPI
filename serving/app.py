from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# -------------------------------
# LOAD MODEL
# -------------------------------
model = joblib.load("models/xgboost_model.pkl")

app = FastAPI()

# -------------------------------
# INPUT SCHEMA
# -------------------------------
class House(BaseModel):
    LotArea: float
    OverallQual: int
    OverallCond: int
    YearBuilt: int
    YearRemodAdd: int
    TotalBsmtSF: float
    GrLivArea: float
    FullBath: int
    HalfBath: int
    TotRmsAbvGrd: int
    Fireplaces: int
    GarageCars: float
    GarageArea: float
    MSZoning: str
    Neighborhood: str
    BldgType: str
    HouseStyle: str
    Exterior1st: str
    KitchenQual: str
    ExterQual: str
    Foundation: str
    CentralAir: str
    PavedDrive: str
    HeatingQC: str

# -------------------------------
# ROOT
# -------------------------------
@app.get("/")
def home():
    return {"message": "House Price Prediction API Running"}

# -------------------------------
# PREDICT ENDPOINT
# -------------------------------
@app.post("/predict")
def predict_price(data: House):
    try:
        df = pd.DataFrame([data.dict()])

        prediction = model.predict(df)[0]

        return {
            "status": "success",
            "predicted_price": float(prediction)
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }