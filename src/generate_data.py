import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 2000

magnitude = np.random.uniform(2.0, 8.0, n_samples)
depth_km = np.random.uniform(1.0, 700.0, n_samples)
distance_to_fault_km = np.random.uniform(1.0, 300.0, n_samples)
historical_quakes_last_year = np.random.poisson(2.0, n_samples)
soil_type = np.random.choice([0, 1, 2], n_samples)
region_risk_score = np.random.uniform(0.0, 1.0, n_samples)
is_coastal = np.random.choice([0, 1], n_samples)
time_of_day = np.random.choice(range(24), n_samples)

risk_score = (
    1.5 * magnitude
    - 0.003 * depth_km
    + 0.01 * historical_quakes_last_year
    + 0.5 * region_risk_score
    + 0.3 * is_coastal
    - 0.002 * distance_to_fault_km
    + np.random.normal(0, 0.5, n_samples)
)

threshold = np.percentile(risk_score, 70)
earthquake_occurred = (risk_score >= threshold).astype(int)

df = pd.DataFrame(
    {
        "magnitude": magnitude,
        "depth_km": depth_km,
        "distance_to_fault_km": distance_to_fault_km,
        "historical_quakes_last_year": historical_quakes_last_year,
        "soil_type": soil_type,
        "region_risk_score": region_risk_score,
        "is_coastal": is_coastal,
        "time_of_day": time_of_day,
        "earthquake_occurred": earthquake_occurred,
    }
)

df.to_csv("data/earthquake_data.csv", index=False)
print("Dataset saved to data/earthquake_data.csv")
