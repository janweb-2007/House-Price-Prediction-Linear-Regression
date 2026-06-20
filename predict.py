"""
predict.py — Small CLI script to predict California house price
using the trained Linear Regression model from Task 1.

Usage:
    python predict.py
    (then enter feature values when prompted)
"""

import pickle
import pandas as pd

FEATURE_ORDER = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "ocean_proximity_INLAND", "ocean_proximity_ISLAND",
    "ocean_proximity_NEAR BAY", "ocean_proximity_NEAR OCEAN",
]

def load_artifacts():
    with open("linear_regression_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

def predict_price(model, scaler, feature_dict):
    row = pd.DataFrame([feature_dict])[FEATURE_ORDER]
    row_scaled = scaler.transform(row)
    prediction = model.predict(row_scaled)[0]
    return prediction

def main():
    model, scaler = load_artifacts()

    print("Enter house details to predict median house value:\n")
    sample = {
        "longitude": -122.23,
        "latitude": 37.88,
        "housing_median_age": 41.0,
        "total_rooms": 880.0,
        "total_bedrooms": 129.0,
        "population": 322.0,
        "households": 126.0,
        "median_income": 8.3252,
        "ocean_proximity_INLAND": 0,
        "ocean_proximity_ISLAND": 0,
        "ocean_proximity_NEAR BAY": 1,
        "ocean_proximity_NEAR OCEAN": 0,
    }

    print("Example input (Bay Area block group):")
    for k, v in sample.items():
        print(f"  {k}: {v}")

    price = predict_price(model, scaler, sample)
    print(f"\nPredicted Median House Value: ${price:,.2f}")

if __name__ == "__main__":
    main()
