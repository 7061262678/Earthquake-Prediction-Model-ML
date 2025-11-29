import pandas as pd
import joblib
import json
import os
import numpy as np

if not os.path.exists("models/best_model_name.txt"):
    raise FileNotFoundError("Run src/train_models.py first to create models.")

with open("models/best_model_name.txt", "r") as f:
    best_model_name = f.read().strip()

model_path = f"models/{best_model_name.lower()}_model.pkl"
model = joblib.load(model_path)

print("Loaded model:", best_model_name)

magnitude = float(input("Enter magnitude (2.0 - 8.0): "))
depth_km = float(input("Enter depth in km (1 - 700): "))
distance_to_fault_km = float(input("Enter distance to nearest fault in km (1 - 300): "))
historical_quakes_last_year = int(input("Enter number of quakes in last year (0 - 15): "))
soil_type = int(input("Enter soil type (0=rock, 1=sediment, 2=soft-soil): "))
region_risk_score = float(input("Enter region risk score (0.0 - 1.0): "))
is_coastal = int(input("Is region coastal? (0=No, 1=Yes): "))
time_of_day = int(input("Enter hour of day (0 - 23): "))

sample = pd.DataFrame(
    {
        "magnitude": [magnitude],
        "depth_km": [depth_km],
        "distance_to_fault_km": [distance_to_fault_km],
        "historical_quakes_last_year": [historical_quakes_last_year],
        "soil_type": [soil_type],
        "region_risk_score": [region_risk_score],
        "is_coastal": [is_coastal],
        "time_of_day": [time_of_day],
    }
)

prob = None
if hasattr(model, "predict_proba"):
    prob = model.predict_proba(sample)[0][1]
else:
    if hasattr(model, "decision_function"):
        score = model.decision_function(sample)[0]
        prob = 1 / (1 + np.exp(-score))

prediction = model.predict(sample)[0]

print("Predicted label (1=earthquake likely, 0=not likely):", int(prediction))
if prob is not None:
    print("Predicted probability of earthquake:", round(float(prob), 4))
