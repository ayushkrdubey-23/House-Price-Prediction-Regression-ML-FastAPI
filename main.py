import pandas as pd
import joblib

# -------------------------------
# LOAD TRAINED MODEL
# -------------------------------
model = joblib.load("models/best_model.pkl")

print("\nHouse Price Prediction System")
print("----------------------------------")

# -------------------------------
# TAKE USER INPUT
# -------------------------------
LotArea = float(input("Enter Lot Area: "))
OverallQual = int(input("Enter Overall Quality (1-10): "))
OverallCond = int(input("Enter Overall Condition (1-10): "))
YearBuilt = int(input("Enter Year Built: "))
YearRemodAdd = int(input("Enter Year Remodeled: "))
TotalBsmtSF = float(input("Enter Basement Area: "))
GrLivArea = float(input("Enter Living Area: "))
FullBath = int(input("Enter Full Bathrooms: "))
HalfBath = int(input("Enter Half Bathrooms: "))
TotRmsAbvGrd = int(input("Enter Total Rooms: "))
Fireplaces = int(input("Enter Number of Fireplaces: "))
GarageCars = float(input("Enter Garage Capacity: "))
GarageArea = float(input("Enter Garage Area: "))

# Categorical Inputs
MSZoning = input("Enter Zoning (RL/RM/FV): ")
Neighborhood = input("Enter Neighborhood (NAmes/CollgCr/OldTown): ")
BldgType = input("Enter Building Type (1Fam/Twnhs): ")
HouseStyle = input("Enter House Style (1Story/2Story): ")
Exterior1st = input("Enter Exterior (VinylSd/MetalSd): ")
KitchenQual = input("Enter Kitchen Quality (TA/Gd/Ex): ")
ExterQual = input("Enter Exterior Quality (TA/Gd/Ex): ")
Foundation = input("Enter Foundation (PConc/CBlock): ")
CentralAir = input("Central Air (Y/N): ")
PavedDrive = input("Paved Drive (Y/N): ")
HeatingQC = input("Heating Quality (Ex/Gd/TA): ")

# -------------------------------
# CREATE DATAFRAME
# -------------------------------
input_data = pd.DataFrame([{
    "LotArea": LotArea,
    "OverallQual": OverallQual,
    "OverallCond": OverallCond,
    "YearBuilt": YearBuilt,
    "YearRemodAdd": YearRemodAdd,
    "TotalBsmtSF": TotalBsmtSF,
    "GrLivArea": GrLivArea,
    "FullBath": FullBath,
    "HalfBath": HalfBath,
    "TotRmsAbvGrd": TotRmsAbvGrd,
    "Fireplaces": Fireplaces,
    "GarageCars": GarageCars,
    "GarageArea": GarageArea,
    "MSZoning": MSZoning,
    "Neighborhood": Neighborhood,
    "BldgType": BldgType,
    "HouseStyle": HouseStyle,
    "Exterior1st": Exterior1st,
    "KitchenQual": KitchenQual,
    "ExterQual": ExterQual,
    "Foundation": Foundation,
    "CentralAir": CentralAir,
    "PavedDrive": PavedDrive,
    "HeatingQC": HeatingQC
}])

# -------------------------------
# PREDICTION
# -------------------------------
prediction = model.predict(input_data)[0]

print("\n Predicted House Price: ₹", round(prediction, 2))