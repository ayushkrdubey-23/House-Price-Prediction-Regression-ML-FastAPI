#  House Price Prediction using Machine Learning & FastAPI

##  Project Overview

This project builds an end-to-end Machine Learning system to predict house prices based on property features such as area, quality, location, and amenities.

It includes:

* Data preprocessing & feature engineering
* Multiple regression models
* XGBoost (advanced model)
* Visualization & evaluation
* FastAPI deployment (real-time prediction API)

---

##  Problem Statement

Accurately estimating house prices is crucial for:

* Buyers → fair purchase decisions
* Sellers → correct listing price
* Banks → loan approval & risk analysis
* Real estate platforms → automated pricing

This project solves the problem using Machine Learning models trained on housing data.

---

##  Industry Relevance

This project simulates real-world systems used by:

* Property platforms (Zillow, MagicBricks)
* Banks for loan evaluation
* Real estate analytics companies

It demonstrates:

* Feature engineering
* Model comparison
* API deployment
* End-to-end ML pipeline

---

##  Tech Stack

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* XGBoost
* FastAPI
* Uvicorn

---

##  Dataset

* Synthetic housing dataset (1000 rows)
* Features include:

  * LotArea
  * OverallQual
  * YearBuilt
  * GrLivArea
  * GarageArea
  * Neighborhood
  * and more

---

##  Models Used

* Linear Regression
* Random Forest Regressor
* XGBoost Regressor (Final Model)

---

##  Model Evaluation

Evaluation Metrics:

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)
* R² Score

--> XGBoost performed best due to handling non-linear relationships.

---

##  Visualizations

Saved in `/outputs`:

* Actual vs Predicted Prices
* Residual Distribution
* Residual Scatter Plot

These help in understanding:

* Model accuracy
* Error distribution
* Prediction reliability

---

##  API Deployment (FastAPI)

The trained model is deployed using FastAPI.

### Endpoint:

```bash
POST /predict
```

### Sample Input:

```json
{
  "LotArea": 5000,
  "OverallQual": 7,
  "OverallCond": 5,
  "YearBuilt": 2005,
  "YearRemodAdd": 2015,
  "TotalBsmtSF": 800,
  "GrLivArea": 1500,
  "FullBath": 2,
  "HalfBath": 1,
  "TotRmsAbvGrd": 6,
  "Fireplaces": 1,
  "GarageCars": 2,
  "GarageArea": 400,
  "MSZoning": "RL",
  "Neighborhood": "NAmes",
  "BldgType": "1Fam",
  "HouseStyle": "2Story",
  "Exterior1st": "VinylSd",
  "KitchenQual": "Gd",
  "ExterQual": "TA",
  "Foundation": "PConc",
  "CentralAir": "Y",
  "PavedDrive": "Y",
  "HeatingQC": "Ex"
}
```

### Output:

```json```
{
  "predicted_price": 260003.04

  
}

---

##  How to Run Project

### 1. Clone Repository

```bash
git clone https://github.com/your-username/House-Price-Prediction.git
cd House-Price-Prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train Model

```bash
python src/train_xgboost.py
```

### 4. Run API

```bash
uvicorn serving.app:app --reload
```

### 5. Open in Browser

```
http://127.0.0.1:8000/docs
```

---

##  Project Structure

```
House-Price-Prediction/
│
├── data/
├── notebooks/
├── src/       #Contains file to Train models
├── models/
├── outputs/   #Contains Outputs as Graphs
├── images/    #Screenshot of API & Terminal output
├── serving/   #API
├── main.py
├── requirements.txt
└── README.md
```

---

##  Screenshots

Include:

* Dataset preview
* EDA graphs
* Model evaluation results
* API Swagger UI
* Prediction output

All of this contains in the images and outputs folder

---

##  Key Learnings

* End-to-end ML pipeline development
* Feature engineering techniques
* Model comparison & evaluation
* Handling data leakage issues
* Deploying ML model using FastAPI

---

## Conclusion

This project demonstrates how Machine Learning can be used to build an intelligent pricing system for real estate applications. It bridges the gap between data science and real-world deployment.

---

##  Author

**Ayush Kumar Dubey**
**(Student Btech-CSE)**

---

